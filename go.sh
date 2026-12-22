#!/bin/bash
# ONE script for every session. Run it from the Mac, in the project folder:
#
#   ./go.sh setup     ONE TIME, at home with internet: SSH keys (type each Pi's
#                     password once, never again), passwordless sudo, chrony,
#                     OpenCV, prompt banner on both Pis.
#   ./go.sh home      full home session: clocks, copy code, start both cameras,
#                     open the camera views, run the 3D tracker.
#   ./go.sh beach     same for the beach, plus the court-calibration step.
#   ./go.sh check     only check: Pis reachable? clocks synced? power/heat OK?
#   ./go.sh views     open both camera views in the browser
#   ./go.sh tracker [beach]   restart only the 3D tracker
#   ./go.sh stop      stop the camera programs on both Pis
#   ./go.sh off       shut both Pis down (wait for the green LEDs to stop)
#
# Every step prints OK / PROBLEM in plain words and tells you what to do.

cd "$(dirname "$0")" || exit 1
ROOT=$(pwd)

PODS="A B"
pod_user() { [ "$1" = A ] && echo ryanbjork02 || echo ryanbjork01; }
pod_homeip() { [ "$1" = A ] && echo 192.168.1.214 || echo 192.168.1.180; }

SSH_OPTS="-o ConnectTimeout=6 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=5"
B='\033[1m'; G='\033[32m'; R='\033[31m'; Y='\033[33m'; N='\033[0m'
say()  { echo -e "\n${B}== $*${N}"; }
ok()   { echo -e "   ${G}OK${N}  $*"; }
bad()  { echo -e "   ${R}PROBLEM${N}  $*"; }
warn() { echo -e "   ${Y}NOTE${N}  $*"; }
ask()  { local a; read -r -p "   $1 [y/n] " a; [ "$a" = y ] || [ "$a" = Y ]; }

# ---------------------------------------------------------------- finding the Pis
# Tries the network name first (works on home Wi-Fi AND the iPhone hotspot,
# even IPv6-only), then the home IP. Saves the winner in HOST_A / HOST_B.
find_pod() {   # $1 = A|B, $2 = extra ssh options (e.g. BatchMode)
  local cam=$1 u; u=$(pod_user "$cam")
  for h in "$u.local" "$(pod_homeip "$cam")"; do
    if ssh $SSH_OPTS $2 -o BatchMode=yes "$u@$h" true 2>/dev/null; then
      eval "HOST_$cam=$h"; return 0
    fi
  done
  return 1
}
host_of() { eval echo "\$HOST_$1"; }
on_pod() { local cam=$1; shift; ssh $SSH_OPTS -o BatchMode=yes "$(pod_user "$cam")@$(host_of "$cam")" "$@"; }

find_pods() {
  say "Looking for the Pis"
  local missing=0
  for cam in $PODS; do
    if find_pod "$cam"; then ok "camera $cam = $(pod_user "$cam")@$(host_of "$cam")"
    else
      bad "camera $cam ($(pod_user "$cam")) not reachable."
      echo "      Is it powered on (green LED flickers) and on the same Wi-Fi / hotspot as the Mac?"
      echo "      Hotspot: keep the iPhone's Personal Hotspot screen open while the Pis join (~1 min)."
      echo "      If it asks for a password: run ./go.sh setup once at home."
      missing=1
    fi
  done
  [ $missing = 0 ] || { echo; ask "Continue without the missing camera?" || exit 1; }
}
pods_found() { for cam in $PODS; do [ -n "$(host_of "$cam")" ] && echo "$cam"; done; }

# ---------------------------------------------------------------- the Mac's side
mac_addresses() {   # every address the Pis might reach the Mac at
  local v4 v6
  v4=$(ipconfig getifaddr en0 2>/dev/null); case "$v4" in 169.254.*) v4="";; esac
  v6=$(ifconfig en0 2>/dev/null | awk '/inet6/ && /secured/ && !/fe80/ {print $2}' | head -1)
  echo $v4 $v6
}

mac_prepare() {
  say "Mac: time server"
  echo "   (the Mac may ask for YOUR MAC's password once)"
  sudo -v || { bad "need the Mac password to start the time server"; exit 1; }
  # iPhone hotspot: the Mac must not answer from a 'temporary' IPv6 address,
  # or the Pis throw the time replies away (found 2026-12-20).
  local v4; v4=$(ipconfig getifaddr en0 2>/dev/null)
  case "$v4" in 192.168.*) ;; *)
    sudo sysctl -qw net.inet6.ip6.use_tempaddr=0 >/dev/null
    for t in $(ifconfig en0 | awk '/inet6/ && /temporary/ {print $2}'); do
      sudo ifconfig en0 inet6 "$t" delete && warn "removed temporary IPv6 address $t (hotspot fix)"
    done
    RESTART_CHRONY=1 ;;
  esac
  if pgrep -f chrony_server.conf >/dev/null && [ -z "$RESTART_CHRONY" ]; then
    ok "time server already running"
  else
    sudo pkill -f '[c]hrony_server.conf' 2>/dev/null; sleep 1
    if sudo /opt/homebrew/sbin/chronyd -x -f "$ROOT/mac/chrony_server.conf"; then
      sleep 1; pgrep -f chrony_server.conf >/dev/null && ok "time server started (runs in the background)" \
        || bad "time server did not start (try: sudo /opt/homebrew/sbin/chronyd -x -d -f mac/chrony_server.conf)"
    else bad "time server did not start"; fi
  fi
  ok "Mac addresses: ${v4:-no IPv4} $(mac_addresses | tr ' ' '\n' | grep : )"
}

# ---------------------------------------------------------------- per-Pi steps
push_code() {
  say "Copying the latest code + calibration to the Pis"
  for cam in $(pods_found); do
    if scp -q $SSH_OPTS -o BatchMode=yes "$ROOT"/pi/*.py "$ROOT"/pi/pod_prepare.sh \
         "$ROOT/calibration/cam_$cam.json" "$(pod_user "$cam")@$(host_of "$cam"):" ; then
      ok "camera $cam: pi/*.py + cam_$cam.json copied"
    else bad "camera $cam: copy failed"; fi
  done
}

# The Mac's address as this Pi sees it (from the SSH connection itself = proven reachable)
mac_seen_by() {
  local a; a=$(on_pod "$1" 'echo $SSH_CLIENT' | awk '{print $1}')
  case "$a" in fe80*) a="$a%wlan0";; esac
  echo "$a"
}

prepare_pods() {
  say "Pis: Wi-Fi power saving off + clock sync (up to 30 s)"
  local addrs; addrs=$(mac_addresses)
  for cam in $(pods_found); do
    local seen; seen=$(mac_seen_by "$cam"); eval "MACSEEN_$cam='$seen'"
    local out; out=$(on_pod "$cam" "sudo -n bash ~/pod_prepare.sh ${seen%%\%*} $addrs" 2>&1)
    local res; res=$(echo "$out" | grep '^RESULT')
    if [ -z "$res" ]; then
      bad "camera $cam: prepare failed:"; echo "$out" | sed 's/^/      /'
      echo "      (sudo asking for a password? run ./go.sh setup once at home)"; continue
    fi
    local synced offset thr temp settings
    synced=$(echo "$res" | sed 's/.*synced=\([^ ]*\).*/\1/')
    offset=$(echo "$res" | sed 's/.*offset=\([^ ]*\).*/\1/' | tr _ ' ')
    thr=$(echo "$res" | sed 's/.*throttled=\([^ ]*\).*/\1/')
    temp=$(echo "$res" | sed 's/.*temp=\([^ ]*\).*/\1/')
    settings=$(echo "$res" | sed 's/.*ball_settings=\([^ ]*\).*/\1/')
    if [ "$synced" = yes ]; then ok "camera $cam: clock locked to the Mac ($offset)"
    else bad "camera $cam: clock NOT synced. chrony sources on the Pi:"; echo "$out" | grep -v RESULT | sed 's/^/      /'
         echo "      Tracking will pair nothing. Check the Mac time server, then run ./go.sh check again."; fi
    [ "$thr" = 0x0 ] && ok "camera $cam: power OK, temperature $temp" \
      || bad "camera $cam: power/heat warning (throttled=$thr, temp $temp). Weak power bank/cable or too hot."
    [ "$settings" = yes ] || warn "camera $cam: no saved ball color yet -> open its view, click the ball, press Save"
  done
}

stop_cams() {   # [b]all_live trick: the pattern must not match this ssh command itself
  for cam in $(pods_found); do
    on_pod "$cam" "pkill -f '[b]all_live.py|[l]ive_view.py|[c]apture_calib.py|[c]apture_one.py'; true"
  done
}

start_cams() {   # $1 = extra ball_live.py options
  say "Starting the ball detector on each camera"
  stop_cams; sleep 2
  for cam in $(pods_found); do
    local mac; eval "mac=\$MACSEEN_$cam"; [ -n "$mac" ] || mac=$(mac_seen_by "$cam")
    on_pod "$cam" "cd ~ && nohup setsid python3 ball_live.py $cam --mac '$mac' $1 > ball_live.log 2>&1 < /dev/null &"
  done
  echo "   waiting for the cameras to settle (8 s)..."; sleep 8
  for cam in $(pods_found); do
    if on_pod "$cam" "pgrep -f '[b]all_live.py' >/dev/null"; then
      ok "camera $cam running, sending to the Mac  (log on the Pi: ~/ball_live.log)"
    else
      bad "camera $cam: ball_live.py stopped. Last lines of its log:"
      on_pod "$cam" "tail -15 ~/ball_live.log" | sed 's/^/      /'
    fi
  done
}

open_views() {
  local a b; a=$(host_of A); b=$(host_of B)
  local url="file://$ROOT/mac/both_views.html?a=${a:-ryanbjork02.local}&b=${b:-ryanbjork01.local}"
  open "$url" 2>/dev/null || echo "   open in a browser: $url"
  ok "camera views opened in the browser (click the ball there to set its color, then Save)"
}

run_tracker() {   # $1 = extra tracker options
  say "3D tracker (close the window or Ctrl+C to stop; the cameras keep running)"
  python3 "$ROOT/mac/tracker.py" $1
  echo
  echo "   Tracker stopped. Restart it:      ./go.sh tracker $( [ -n "$1" ] && echo beach)"
  echo "   Stop cameras:  ./go.sh stop       Shut the Pis down:  ./go.sh off"
}

court_step() {
  say "Court calibration"
  echo "   1. Put the cone on court corner '1'. Make sure the cameras are in their final spots."
  echo "   2. In the browser page: per camera Grab from Pi -> Detect court (or Place corners)"
  echo "      -> Mark cone corner -> Calibrate -> check the drawn lines -> Save."
  python3 "$ROOT/mac/court_app.py" --pi-a "$(host_of A)" --pi-b "$(host_of B)" --preset beach &
  local app=$!; sleep 2; open http://localhost:8090
  read -r -p "   Press Enter here when BOTH cameras are saved... "
  kill $app 2>/dev/null
  push_code       # sends the new cam_A/B.json to the Pis
}

# ---------------------------------------------------------------- commands
cmd_setup() {
  say "One-time setup (at home, with internet)"
  if [ ! -f ~/.ssh/id_ed25519 ]; then
    ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C "volleyball-mac" && ok "made an SSH key for this Mac"
  fi
  for cam in $PODS; do
    local u; u=$(pod_user "$cam")
    echo -e "\n   ${B}Camera $cam ($u)${N}: type the Pi's password when asked (once for the key, once more for sudo)."
    local h=""
    for c in "$u.local" "$(pod_homeip "$cam")"; do
      ssh-keygen -R "$c" >/dev/null 2>&1           # forget old keys (e.g. after reflashing)
      ssh $SSH_OPTS -o BatchMode=yes "$u@$c" true 2>/dev/null && { h=$c; break; }   # key already works
      ssh -o ConnectTimeout=6 -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$u@$c" true 2>&1 \
        | grep -q "Permission denied" || continue                                   # not reachable here
      ssh-copy-id -i ~/.ssh/id_ed25519.pub $SSH_OPTS "$u@$c" && { h=$c; break; }
    done
    [ -n "$h" ] || { bad "camera $cam not reachable or key not installed, skipped"; continue; }
    ok "camera $cam: SSH key works (no more passwords) at $u@$h"
    eval "HOST_$cam=$h"
    scp -q $SSH_OPTS "$ROOT/pi/pod_install.sh" "$u@$h:" &&
    ssh -t $SSH_OPTS "$u@$h" "sudo bash ~/pod_install.sh $u $cam" && ok "camera $cam set up"
  done
  push_code
  echo -e "\n   Done. From now on: ./go.sh home   or   ./go.sh beach"
}

cmd_check() {
  find_pods; mac_prepare; push_code; prepare_pods
}

cmd_home() {
  cmd_check
  start_cams ""
  open_views
  run_tracker ""
}

cmd_beach() {
  echo -e "${B}BEACH SESSION${N}  (Mac, both Pis and iPhone hotspot on; hotspot screen open)"
  cmd_check
  if ask "Calibrate the court now? (y = first run at this court / cameras moved)"; then
    start_cams "--beach --no-roi"
    court_step
  fi
  start_cams "--beach"
  open_views
  run_tracker "--beach"
}

case "$1" in
  setup)   cmd_setup ;;
  home)    cmd_home ;;
  beach)   cmd_beach ;;
  check)   cmd_check ;;
  views)   find_pods; open_views ;;
  tracker) [ "$2" = beach ] && run_tracker "--beach" || run_tracker "" ;;
  stop)    find_pods; stop_cams; ok "camera programs stopped" ;;
  off)     find_pods; for cam in $(pods_found); do on_pod "$cam" "sudo -n poweroff" 2>/dev/null; ok "camera $cam shutting down"; done
           echo "   Unplug only after the green LEDs stop blinking." ;;
  *)       sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
