#!/bin/sh
set -eu
[ "$(id -u)" -ne 0 ]
python - <<'PY'
import os, re, subprocess
from pathlib import Path
import brynse
expected = os.environ['EXPECTED']
for tool in ('ffmpeg', 'ffprobe'):
    line = subprocess.check_output([tool, '-version'], text=True).splitlines()[0]
    print(line)
    if not re.match(r'^'+tool+r' version n?'+re.escape(expected)+r'(?:[.\s+\-]|$)', line):
        raise SystemExit('VERSION_MISMATCH: '+expected)
if not Path(brynse.__file__).resolve().is_relative_to(Path('/candidate/src')):
    raise SystemExit('SOURCE_MISMATCH')
PY
python -m pytest -q -p no:cacheprovider --junitxml=/tmp/compat.xml
python - <<'PY'
import xml.etree.ElementTree as ET
cases = ET.parse('/tmp/compat.xml').findall('.//testcase')
passed = sum(not any(c.find(t) is not None for t in ('skipped','failure','error')) for c in cases)
print(f'PUBLIC_SUITE_COUNT={len(cases)} PASS={passed}')
if len(cases) < 1614 or passed < 1593:
    raise SystemExit('PUBLIC_SUITE_COUNT_GATE=FAIL')
PY
