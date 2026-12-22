#!/bin/bash
# Runs ON a Pi, as root, ONCE (needs internet, so do it at home). go.sh setup does this:
#   sudo bash ~/pod_install.sh <user> <A|B>
# Installs chrony + OpenCV, lets <user> use sudo without a password (so go.sh can
# run everything without you typing), and adds the camera-name prompt.
set -e
USER_NAME="$1"; CAM="$2"

echo "== installing chrony and OpenCV (takes a few minutes the first time)"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq chrony python3-opencv

echo "== passwordless sudo for $USER_NAME"
echo "$USER_NAME ALL=(ALL) NOPASSWD: ALL" > /etc/sudoers.d/020_volleyball
chmod 440 /etc/sudoers.d/020_volleyball
visudo -cf /etc/sudoers.d/020_volleyball

echo "== prompt banner"
RC="/home/$USER_NAME/.bashrc"
if ! grep -q "VOLLEYBALL POD" "$RC"; then
  if [ "$CAM" = "A" ]; then COLOR=33; else COLOR=36; fi
  cat >> "$RC" <<EOF

# VOLLEYBALL POD (added by pod_install.sh)
PS1="\[\e[1;${COLOR}m\]📷 CAM $CAM\[\e[0m\] \$PS1"
echo -e "\e[1;${COLOR}m=== This is CAMERA $CAM ($USER_NAME) ===\e[0m"
EOF
fi
echo "== done"
