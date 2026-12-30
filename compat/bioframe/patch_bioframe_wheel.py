"""Build the local pandas compatibility wheel from the upstream bioframe wheel."""

import argparse
import base64
import csv
import hashlib
import io
import zipfile
from pathlib import Path


UPSTREAM_SHA256 = "5db243f74cd2deafbf3b664e0cfd6e9d5e736e01143747aa52d99409c8315574"
PATCHED_WHEEL = "bioframe-0.8.0+cfizz.1-py3-none-any.whl"
UPSTREAM_DIST_INFO = "bioframe-0.8.0.dist-info/"
DIST_INFO = "bioframe-0.8.0+cfizz.1.dist-info/"


def patch_wheel(source, output):
    upstream = source.read_bytes()
    digest = hashlib.sha256(upstream).hexdigest()
    if digest != UPSTREAM_SHA256:
        raise ValueError(f"Upstream wheel SHA-256 is {digest}. Expected {UPSTREAM_SHA256}.")

    with zipfile.ZipFile(io.BytesIO(upstream)) as archive:
        files = {
            name.replace(UPSTREAM_DIST_INFO, DIST_INFO, 1): archive.read(name)
            for name in archive.namelist()
        }

    ops = "bioframe/ops.py"
    loop = b"    for group_keys, df_group_idxs in df_groups.items():\n"
    files[ops] = (
        files[ops]
        .replace(
            b"    df_groups = df.groupby(group_list, observed=True).groups\n",
            b"    df_groups = df.groupby("
            b"ck if len(group_list) == 1 else group_list, observed=True).groups\n",
        )
        .replace(
            b"        if isinstance(group_keys, str):\n            group_keys = (group_keys,)\n", b""
        )
        .replace(
            loop, loop + b"        if len(group_list) == 1:\n            group_keys = (group_keys,)\n"
        )
    )

    metadata = DIST_INFO + "METADATA"
    files[metadata] = files[metadata].replace(
        b"\nVersion: 0.8.0\n", b"\nVersion: 0.8.0+cfizz.1\n", 1
    )
    record = DIST_INFO + "RECORD"
    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest)
    for name, contents in sorted(files.items()):
        if name == record:
            writer.writerow((name, "", ""))
        else:
            checksum = base64.urlsafe_b64encode(hashlib.sha256(contents).digest())
            writer.writerow((name, "sha256=" + checksum.decode("ascii").rstrip("="), len(contents)))
    files[record] = manifest.getvalue().encode("utf-8")

    with zipfile.ZipFile(output, "w") as archive:
        for name in sorted(files, key=lambda path: (path.startswith(DIST_INFO), path)):
            member = zipfile.ZipInfo(name, (2020, 2, 2, 0, 0, 0))
            member.create_system = 3
            archive.writestr(member, files[name], zipfile.ZIP_DEFLATED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path, help="Path to the upstream bioframe 0.8.0 wheel")
    args = parser.parse_args()
    output = Path.cwd() / PATCHED_WHEEL
    if args.wheel.resolve() == output.resolve():
        parser.error("The input wheel must have a different path from the output wheel")
    try:
        patch_wheel(args.wheel, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
