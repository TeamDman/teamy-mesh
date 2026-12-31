# SPDX-License-Identifier: MPL-2.0
from pathlib import Path
from urllib.request import urlopen
import hashlib

url = "https://codeload.github.com/JeffreyXiang/FlexGEMM/tar.gz/b1965ad0ae4bc8488d13b5280afb54439ce27359"
with urlopen(url, timeout=45) as response:
    assert response.url == url
    data = response.read(441728)
assert len(data) == 441727
assert hashlib.sha256(data).hexdigest() == "4e842e9461994ce326aba6feeb5e188b76d7ba31caeabfc91bd1bfccd2c73dec"
with Path("/tmp/flex.tar.gz").open("xb") as dest:
    dest.write(data)
