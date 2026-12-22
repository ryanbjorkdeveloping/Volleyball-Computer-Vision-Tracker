#!/bin/bash
# Runs ON a Pi, as root, at the start of every session (go.sh does this for you):
#   sudo bash ~/pod_prepare.sh <Mac address> [<Mac address> ...]
# Turns Wi-Fi power saving off, points chrony at the Mac (by name AND by every
# address given), restarts chrony, waits for the clock to lock, and prints a
# short health report. The last line starts with RESULT so go.sh can read it.

ADDRS="$*"

iw wlan0 set power_save off 2>/dev/null

# chrony: one server line per way of reaching the Mac; chrony uses whichever answers.
tmp=$(mktemp)
{
  echo "# written by pod_prepare.sh (go.sh) $(date)"
  echo "server MacBook-Pro-5.local iburst minpoll 0 maxpoll 4 prefer"
  for a in $ADDRS; do
    case "$a" in
      fe80*|*%*|169.254.*) ;;          # chrony refuses link-local addresses
      *) echo "server $a iburst minpoll 0 maxpoll 4" ;;
    esac
  done
  echo "makestep 0.1 -1"
} > "$tmp"
mkdir -p /etc/chrony/conf.d
install -m 644 "$tmp" /etc/chrony/conf.d/mac.conf
rm -f "$tmp"
sed -i 's/^pool /#pool /' /etc/chrony/chrony.conf     # no internet time servers
systemctl restart chrony                              # re-looks-up the Mac's name

synced=no
for i in $(seq 1 30); do
  if chronyc -n sources 2>/dev/null | grep -q '^\^\*'; then synced=yes; break; fi
  sleep 1
done
chronyc makestep >/dev/null 2>&1      # jump the clock now if it is far off
sleep 1

offset=$(chronyc tracking 2>/dev/null | awk -F': ' '/^System time/ {print $2}' | awk '{printf "%.2f ms %s", $1*1000, $3}')
throttled=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)
temp=$(vcgencmd measure_temp 2>/dev/null | cut -d= -f2)
settings=no; ls /home/*/ball_settings_*.json >/dev/null 2>&1 && settings=yes

echo "chrony sources:"; chronyc -n sources 2>/dev/null | tail -n +3
echo "RESULT synced=$synced offset=${offset// /_} throttled=$throttled temp=$temp ball_settings=$settings"
