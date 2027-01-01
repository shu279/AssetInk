#!/bin/bash
# GCE runs this as root at every boot, independently of the Mac and browser.
set -eu
if ! systemctl is-active --quiet assetink-idle.timer; then
  systemd-run --unit=assetink-idle --on-active=30min --timer-property=AccuracySec=1s \
    /usr/bin/systemctl poweroff
fi
