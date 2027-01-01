#!/bin/bash
# Runs the tests one after another on the graphics unit and writes report.txt.
# Installs nothing and needs no root. Start it again after a freeze, it goes on with the next test.
cd "$(dirname "$0")" || exit
export BEIGNET_TEST_KERNELS=$PWD/kernels
report=report.txt max_resets=3
exec 9<report.sh
flock -n 9 || { echo "The tests are running already"; exit 1; }

device=$(./utest none 2>&1 </dev/null) # only prints the name of the device
if [ $? = 77 ]; then echo "$device"; exit 1; fi
driver="Driver: $(head -1 <<<"$device")"
mapfile -t names < <(./utest -l)
if [ ${#names[@]} = 0 ]; then echo "utest has no list of tests"; exit 1; fi
if [ -s $report ] && [ "$(head -1 $report)" != "$driver" ]; then mv $report $report.old; fi # of another version

if [ ! -s $report ]; then
  {
    echo "$driver"
    echo "Processor: $(sed -n 's/^model name.*: //p' /proc/cpuinfo | head -1)"
    for card in /sys/class/drm/card?/device; do echo "Graphics: $(cat "$card/vendor" "$card/device" | xargs)"; done
    echo "System: $(. /etc/os-release; echo "$PRETTY_NAME"), Linux $(uname -r)"
    echo
  } >$report
elif [ -n "$(tail -c1 $report)" ]; then
  echo ": NO RESULT, the computer froze or the run was stopped" >>$report
fi

echo "Save your work first: an error in the driver can freeze the desktop. Ctrl+C stops the tests."
sleep 5
trap 'sed -i "\$d" $report; echo; exit 130' INT # this test runs again the next time
for i in "${!names[@]}"; do
  name=${names[i]}
  grep -q "^$name:" $report && continue
  printf '\r\033[K%d/%d %s' $((i + 1)) ${#names[@]} "$name"
  printf '%s' "$name" >>$report
  sync $report # the name has to survive a freeze
  output=$(timeout -k 5 120 ./utest "$name" 2>&1 </dev/null)
  code=$?
  if [ $code = 0 ]; then
    echo ": ok" >>$report
  else
    printf ': FAILED, exit code %d\n%s\n' $code "$(tail -n 15 <<<"$output" | cut -c1-300 | sed 's/^/    /')" >>$report
  fi
  if [[ $output == *"has reset the GPU"* ]]; then
    echo "    GPU RESET in $name" >>$report
    if [ "$(grep -c '^    GPU RESET' $report)" -ge $max_resets ]; then
      echo "Stopped after $max_resets resets of the GPU" >>$report
      break
    fi
  fi
done
printf '\r\033[K'
ok=$(grep -c ': ok$' $report)
printf '%d ok, %d failed or without a result\n' "$ok" "$(grep -c -E '^[a-z].*: (FAILED|NO RESULT)' $report)" | tee -a $report
echo "Please attach $PWD/$report to an issue: https://github.com/ilgrad/beignet/issues"
[ "$ok" = ${#names[@]} ]
