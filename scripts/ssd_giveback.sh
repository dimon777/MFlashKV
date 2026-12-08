#!/usr/bin/env bash
# Return drives from the same-host MFlashKV target to the native nvme driver.
#
#   sudo scripts/ssd_giveback.sh [BDF...]
#
# Without arguments it returns the drives ssd_setup.sh took. It stops every
# controller, unloads the module and rebinds each drive. It then runs the
# same check as ssd_setup.sh and fails if Linux now finds a partition or a
# signature on a drive: test data that looks like a partition table or a
# filesystem must not be left for the system to mount. The drives are bound
# to nvme again either way.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/ssd_common.sh"

need_root
if [ $# -eq 0 ]; then
    [ -f "$STATE" ] || die "no BDF given and $STATE is missing; pass the BDFs"
    mapfile -t bdfs <"$STATE"
else
    bdfs=("$@")
fi
[ ${#bdfs[@]} -ge 1 ] || die "no drives to return"
for bdf in "${bdfs[@]}"; do
    valid_bdf "$bdf"
done

if [ -d "/sys/module/$MODULE" ]; then
    # A controller no program has used keeps the module loaded until it is stopped.
    for i in "${!bdfs[@]}"; do
        "$ROOT/target/target_ctl" stop "$i" >/dev/null 2>&1 || true
    done
    rmmod "$MODULE" || die "cannot unload $MODULE; is a program still using it? Nothing was rebound"
fi

for bdf in "${bdfs[@]}"; do
    driver=$(bound_driver "$bdf")
    if [ -n "$driver" ] && [ "$driver" != nvme ]; then
        die "$bdf: bound to '$driver'; not touching it"
    fi
    echo >"/sys/bus/pci/devices/$bdf/driver_override"
    [ -n "$driver" ] || echo "$bdf" >/sys/bus/pci/drivers_probe
done

problems=""
for bdf in "${bdfs[@]}"; do
    for _ in $(seq 50); do
        controller=$(controller_of "$bdf") && [ -n "$(namespaces_of "$controller")" ] && break
        sleep 0.2
    done
    [ "$(bound_driver "$bdf")" = nvme ] || die "$bdf: the nvme driver did not take it back; see dmesg"
    echo "returned: $bdf $(controller_of "$bdf" || true) $(namespaces_of "$(controller_of "$bdf" || true)" | xargs)"
    problems+=$(drive_problems "$bdf")$'\n'
done
rm -f "$STATE"

problems=$(sed '/^$/d' <<<"$problems")
if [ -n "$problems" ]; then
    echo "$problems" >&2
    die "the drives are back on nvme but not clean. Do not mount them. Wipe one with 'blkdiscard -f /dev/nvmeXn1' or 'wipefs -a /dev/nvmeXn1' after checking the name"
fi
echo "all drives are back on nvme and clean"
