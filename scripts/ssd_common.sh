# Shared by ssd_setup.sh and ssd_giveback.sh. Source it; do not run it.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODULE=mflashkv_target
STATE=/run/mflashkv_ssd.bdfs
PATH=$PATH:/sbin:/usr/sbin

die() {
    echo "FAIL: $*" >&2
    exit 1
}

need_root() {
    [ "$(id -u)" -eq 0 ] || die "run as root (sudo $0 ...)"
}

valid_bdf() {
    [[ $1 =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$ ]] || die "$1: expected a full BDF such as 0000:06:00.0"
    [ -d "/sys/bus/pci/devices/$1" ] || die "$1: no such PCI device"
    [ "$(cat "/sys/bus/pci/devices/$1/class")" = 0x010802 ] || die "$1: not an NVMe controller"
}

# Accepts a BDF or a whole-namespace name such as /dev/nvme1n1 or nvme1n1
# and prints the BDF. A name only exists while the nvme driver has the drive.
to_bdf() {
    local name=${1#/dev/} address
    if [[ $name =~ ^nvme[0-9]+n[0-9]+$ ]]; then
        [ -e "/sys/block/$name/device/address" ] || die "$1: no such NVMe namespace on a PCI controller"
        address=$(cat "/sys/block/$name/device/address")
        echo "$address"
    elif [[ $name =~ ^nvme ]]; then
        die "$1: give the whole drive (nvmeXnY), not a partition or controller"
    else
        echo "$1"
    fi
}

# Driver bound to a PCI device, or nothing.
bound_driver() {
    local link=/sys/bus/pci/devices/$1/driver
    [ -e "$link" ] && basename "$(readlink -f "$link")"
    return 0
}

# Native controller name (nvmeX) of a BDF bound to the nvme driver.
controller_of() {
    local c
    for c in /sys/class/nvme/nvme*; do
        [ -e "$c/address" ] && [ "$(cat "$c/address")" = "$1" ] && basename "$c" && return 0
    done
    return 1
}

# Whole-namespace block devices of a native controller, one per line.
namespaces_of() {
    local controller=$1 b
    for b in /sys/block/nvme*; do
        [ -e "$b/device" ] || continue
        [ "$(basename "$(readlink -f "$b/device")")" = "$controller" ] && basename "$b"
    done
    return 0
}

# Prints every reason the drive at BDF $1 does not count as clean. Prints
# nothing for a clean drive. A drive that cannot be inspected is not clean.
drive_problems() {
    local bdf=$1 controller names name dev found
    controller=$(controller_of "$bdf") || {
        echo "$bdf: no native nvme controller, cannot inspect it"
        return 0
    }
    names=$(namespaces_of "$controller")
    [ -n "$names" ] || {
        echo "$bdf ($controller): no namespace block device, cannot inspect it"
        return 0
    }
    [ "$(wc -w <<<"$names")" -eq 1 ] || echo "$bdf ($controller): several namespaces ($(echo $names)); the target uses namespace 1 only"
    for name in $names; do
        dev=/dev/$name
        # Make the kernel look at the disk again. This fails while a partition is in use.
        blockdev --rereadpt "$dev" 2>/dev/null || echo "$dev: the kernel cannot re-read its partition table (in use?)"
        udevadm settle 2>/dev/null || true
        found=$(ls -d "/sys/block/$name/$name"p* 2>/dev/null | xargs -r -n1 basename | xargs)
        [ -z "$found" ] || echo "$dev: has partitions: $found"
        found=$(ls "/sys/block/$name/holders" 2>/dev/null | xargs)
        [ -z "$found" ] || echo "$dev: in use by: $found"
        found=$(awk -v d="$dev" 'index($1, d) == 1 {print $1 " on " $2}' /proc/mounts | xargs)
        [ -z "$found" ] || echo "$dev: mounted: $found"
        found=$(awk -v d="$dev" 'index($1, d) == 1 {print $1}' /proc/swaps | xargs)
        [ -z "$found" ] || echo "$dev: active swap: $found"
        if found=$(wipefs --noheadings --output TYPE "$dev" 2>&1); then
            [ -z "$found" ] || echo "$dev: has signatures: $(echo $found)"
        else
            echo "$dev: wipefs could not read it: $found"
        fi
    done
}
