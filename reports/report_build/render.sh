#!/bin/bash
# build -> Pages PDF -> page PNGs + section pages
set -e
R="$(cd "$(dirname "$0")" && pwd)"
cd "$R"
node build.js | tail -1
rm -f render/report.pdf render/p*.png render/sheet*.png
osascript -e "tell application \"Pages\"
set d to open POSIX file \"$R/out/Uplift_Modelling_AIML_EL_Report.docx\"
delay 4
export d to POSIX file \"$R/render/report.pdf\" as PDF
close d saving no
end tell"
uv run --quiet --with pymupdf python pages.py "$R" 55 2>&1 | grep -v -i warn
"/Users/chiraanths/Desktop/lockin/aiml EL/uplift-project/.venv/bin/python" sheet.py "$R" 8 >/dev/null
