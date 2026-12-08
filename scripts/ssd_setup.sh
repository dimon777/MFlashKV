#!/usr/bin/env bash
# Hand clean NVMe drives to the same-host MFlashKV target.
#
#   sudo scripts/ssd_setup.sh [-n] DRIVE...
#
# DRIVE is a PCI address (0000:06:00.0) or a name (/dev/nvme1n1).
#
# Every drive is checked before any of them is touched. A drive with a
# partition, a filesystem, RAID or other signature, a holder, a mount or
# active swap stops the script and nothing changes. Clean drives are then
# detached from the native nvme driver and the target module is loaded with
# them, in the order given. That order is the controller index and the
# stripe layout.
#
#   -n               check only, change nothing
#   QUEUE_COUNT=1    I/O queue pairs per drive
#   QUEUE_DEPTH=256  queue depth
#   HUGEPAGES=64     2 MiB pages to keep reserved for host queues
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/ssd_common.sh"

check_only=0
if [ "${1:-}" = -n ]; then
    check_only=1
    shift
fi
[ $# -ge 1 ] || die "usage: $0 [-n] DRIVE...   (0000:06:00.0 or /dev/nvme1n1)"
[ $# -le 8 ] || die "the target takes at most eight drives"
need_root
# A drive the module already holds has no /dev name, so say that before a name fails to resolve.
[ ! -d "/sys/module/$MODULE" ] || die "$MODULE is already loaded$([ -f "$STATE" ] && echo " with $(xargs <"$STATE")"); run scripts/ssd_giveback.sh first"
# Names are resolved once, here. Everything after this uses the PCI address.
resolved=()
for drive in "$@"; do
    bdf=$(to_bdf "$drive")
    resolved+=("$bdf")
done
set -- "${resolved[@]}"
[ "$(getconf PAGESIZE)" = 4096 ] || die "the target needs 4 KiB pages"
ko=$ROOT/target/$MODULE.ko
[ -f "$ko" ] || die "$ko is missing; run 'make target TRANSPORT=local'"

declare -A seen=()
problems=""
for bdf in "$@"; do
    valid_bdf "$bdf"
    [ -z "${seen[$bdf]:-}" ] || die "$bdf: listed twice"
    seen[$bdf]=1
    driver=$(bound_driver "$bdf")
    [ "$driver" = nvme ] || die "$bdf: bound to '${driver:-nothing}', not nvme; it cannot be checked, so it is not taken"
    problems+=$(drive_problems "$bdf")$'\n'
done
problems=$(sed '/^$/d' <<<"$problems")
if [ -n "$problems" ]; then
    echo "$problems" >&2
    die "the drives are not clean; nothing was changed"
fi

serials=()
for bdf in "$@"; do
    controller=$(controller_of "$bdf")
    serial=$(xargs <"/sys/class/nvme/$controller/serial")
    [ -n "$serial" ] || die "$bdf: empty serial number"
    serials+=("$serial")
    echo "clean: $bdf $controller serial=$serial model=$(xargs <"/sys/class/nvme/$controller/model")"
done
if [ "$check_only" = 1 ]; then
    echo "check only: nothing was changed"
    exit 0
fi

want=${HUGEPAGES:-64}
pages=/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages
[ "$(cat "$pages")" -ge "$want" ] || echo "$want" >"$pages"
[ "$(cat "$pages")" -ge "$want" ] || echo "warning: only $(cat "$pages") of $want huge pages reserved" >&2

rebind() {
    for bdf in "$@"; do
        echo >"/sys/bus/pci/devices/$bdf/driver_override"
        echo "$bdf" >/sys/bus/pci/drivers_probe || true
    done
}

printf '%s\n' "$@" >"$STATE"
for bdf in "$@"; do
    echo none >"/sys/bus/pci/devices/$bdf/driver_override"
    echo "$bdf" >/sys/bus/pci/drivers/nvme/unbind
    [ -z "$(bound_driver "$bdf")" ] || {
        rebind "$@"
        rm -f "$STATE"
        die "$bdf: still bound after unbind; all drives were given back"
    }
done

join() {
    local IFS=,
    echo "$*"
}
if ! insmod "$ko" bdfs="$(join "$@")" serials="$(join "${serials[@]}")" \
    queue_count="${QUEUE_COUNT:-1}" queue_depth="${QUEUE_DEPTH:-256}"; then
    dmesg | tail -5 >&2 || true
    rebind "$@"
    rm -f "$STATE"
    die "the module did not load; all drives were given back"
fi
dmesg | grep "$MODULE: index=" | tail -n $((3 * $#)) || true
echo "ready: controller indices 0..$(($# - 1)) in the order given. Return the drives with scripts/ssd_giveback.sh"
