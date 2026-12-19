import base64
import os
import subprocess
import sys

URL = "https://sb-3471302c2cc47ba4.sb.molab.run/"
TOK = os.environ.get("MOLAB_TOKEN", "")
path = sys.argv[1]
out = sys.argv[2]
code = "import base64;print(base64.b64encode(open('%s','rb').read()).decode())" % path
r = subprocess.run([sys.executable, "training/cloud/marimo_exec.py", "--url", URL, "--token", TOK],
                   input=code, capture_output=True, text=True, timeout=300)
s = "".join(ch for ch in r.stdout if ch.isalnum() or ch in "+/=")
data = base64.b64decode(s)
open(out, "wb").write(data)
print("saved", out, len(data), data[:8])
