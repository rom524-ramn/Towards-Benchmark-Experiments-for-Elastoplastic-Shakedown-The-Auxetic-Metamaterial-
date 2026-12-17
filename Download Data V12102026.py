# -*- coding: utf-8 -*-
"""
Download and unpack the data of the package

Introduction (PLEASE READ BEFORE RUNNING)

The codes of this package are on GitHub, and the data they read (the DIC exports, the force
records, the DIC meshes and the FE models) are on Harvard Dataverse:
    https://doi.org/10.7910/DVN/1T1JXJ
This code downloads the data zips from the dataset, checks every zip against its MD5 checksum
(from the file data_checksums.md5 next to this script), and unpacks it in this folder. The zips
keep the folders of the package, so every file ends up where the codes look for it:
    Experimental/data/#2A ... #8A    DIC exports, static images, DIC mesh and force record
    Experimental/data/FE             elastic FE model of the specimen
    Numerical/data                   elastic-perfectly plastic FE job and shakedown basis

You can also download the zips by hand from the dataset page and put them in the folder
'downloads' next to this script. The code then finds them there, checks them and unpacks them,
without going to the internet.

The code only needs the Python standard library (Python 3.8 or later). To run it, from a
terminal in this folder:
    python "Download Data V12102026.py"              everything (1.5 GB of zips, 4.3 GB unpacked)
    python "Download Data V12102026.py" 2A 5B FE     some parts only
or set PARTS in the CONFIG cell and run it in Spyder. Parts: 2A, 2B, 3A, 4A, 4B, 5A, 5B, 6A,
7A, 8A (one test each), FE (needed by every test) and Numerical.

This code is divided as follows:
    CONFIG      dataset, parts to get, folders
    Section 1   zips and their checksums
    Section 2   download
    Section 3   checksum check and unpacking

For questions about the code, see the contact at the end of README.md.

-Rodrigo Manzano, 12/12/2026
"""

import os, sys, json, hashlib, zipfile, urllib.request, urllib.error


# CONFIG
"the dataset of the data on Harvard Dataverse"
DATAVERSE_SERVER = 'https://dataverse.harvard.edu'
DATASET_DOI = 'doi:10.7910/DVN/1T1JXJ'
"parts to get: None for everything, or a list such as ['2A', '5B', 'FE']"
PARTS = None
"keep the zips in 'downloads' after unpacking them (False: delete them)"
KEEP_ZIPS = True

"the package is the folder of this script; the zips are kept in 'downloads'"
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DOWNLOAD_DIR = os.path.join(PACKAGE_DIR, 'downloads')
CHECKSUM_FILE = os.path.join(PACKAGE_DIR, 'data_checksums.md5')
"""
Dataverse refuses requests without a user agent, so a generic one is sent. An API token
(environment variable DATAVERSE_TOKEN) is only needed while the dataset is not published yet.
"""
HEADERS = {'User-Agent': 'Download-Data-script/1.0 (Python urllib)'}
if os.environ.get('DATAVERSE_TOKEN'):
    HEADERS['X-Dataverse-key'] = os.environ['DATAVERSE_TOKEN']
"parts given in the terminal replace PARTS"
if len(sys.argv) > 1:
    PARTS = sys.argv[1:]


# %% Section 1 — zips and their checksums
"""
data_checksums.md5 has one line per zip in the dataset: its MD5 checksum and its name. The part
of a zip is its name without 'Experimental_data_' and '.zip' (Numerical_data.zip is
'Numerical'), and every part fills one folder of the package.
"""
def part_of(zip_name):
    return zip_name.replace('Experimental_data_', '').replace('_data', '').replace('.zip', '')


def folder_of(zip_name):
    part = part_of(zip_name)
    if part == 'Numerical':
        return 'Numerical/data'
    return 'Experimental/data/' + (part if part == 'FE' else '#' + part)


expected_md5 = {}
with open(CHECKSUM_FILE) as fh:
    for line in fh:
        if line.strip():
            digest, zip_name = line.split()
            expected_md5[zip_name] = digest

if PARTS is None:
    wanted = sorted(expected_md5)
else:
    "accept 2A, #2A or 2a"
    asked = {part.strip().lstrip('#').upper() for part in PARTS}
    wanted = sorted(name for name in expected_md5 if part_of(name).upper() in asked)
    unknown = asked - {part_of(name).upper() for name in wanted}
    if unknown:
        sys.exit(f"unknown parts: {sorted(unknown)}; the parts are "
                 f"{', '.join(part_of(name) for name in sorted(expected_md5))}")
print(f"1  {len(wanted)} of {len(expected_md5)} zips: {', '.join(part_of(name) for name in wanted)}")


"MD5 checksum of a file, read in blocks of 1 MB"
def md5_of(path):
    digest = hashlib.md5()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


# %% Section 2 — download
"""
The Dataverse API lists the files of the dataset, each with its MD5 checksum. A zip already in
'downloads' with the right checksum is not downloaded again. Every file is first written as
<name>.part and renamed when it is complete, so an interrupted download is never taken for a
finished one. Dataverse converts some uploads (CSV tables) to its own format; the code always
downloads the original file.

Dataverse may also have unpacked a zip when it was uploaded. If a zip is not in the dataset,
but the files of its folder are, the code downloads those files one by one into their folder
and checks each one against the checksum that Dataverse gives.
"""
"download one file of the dataset to a path, printing the progress every 10 %"
def download(data_file, path, label):
    url = f"{DATAVERSE_SERVER}/api/access/datafile/{data_file['id']}"
    if data_file.get('originalFileFormat'):
        url += '?format=original'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    partial_path = path + '.part'
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as response, \
            open(partial_path, 'wb') as fh:
        total = int(response.headers.get('Content-Length', 0))
        received, shown = 0, -1
        for block in iter(lambda: response.read(1 << 20), b''):
            fh.write(block)
            received += len(block)
            percent = int(100 * received / total) if total else 0
            if total > 20e6 and percent // 10 != shown:
                shown = percent // 10
                print(f"2  {label}: {received / 1e6:7.1f} MB ({percent} %)")
    os.replace(partial_path, path)


os.makedirs(DOWNLOAD_DIR, exist_ok=True)
to_download = [name for name in wanted if not (os.path.isfile(os.path.join(DOWNLOAD_DIR, name))
                                               and md5_of(os.path.join(DOWNLOAD_DIR, name)) == expected_md5[name])]
for zip_name in sorted(set(wanted) - set(to_download)):
    print(f"2  {zip_name}: already downloaded")

unpacked_by_dataverse = []
if to_download:
    listing_url = (f"{DATAVERSE_SERVER}/api/datasets/:persistentId/versions/:latest/files"
                   f"?persistentId={DATASET_DOI}")
    try:
        with urllib.request.urlopen(urllib.request.Request(listing_url, headers=HEADERS)) as response:
            dataset_files = json.load(response)['data']
    except urllib.error.HTTPError as error:
        sys.exit(f"cannot read the dataset {DATASET_DOI} ({error.code}). If it is not published yet, set "
                 f"DATAVERSE_TOKEN; or download the zips by hand and put them in {DOWNLOAD_DIR}")
    "every file of the dataset by its original name"
    by_name = {entry['dataFile'].get('originalFileName') or entry['dataFile']['filename']: entry
               for entry in dataset_files}
    for zip_name in to_download:
        if zip_name in by_name:
            download(by_name[zip_name]['dataFile'], os.path.join(DOWNLOAD_DIR, zip_name), zip_name)
            continue
        folder = folder_of(zip_name)
        loose = [entry for entry in dataset_files
                 if (entry.get('directoryLabel') or '').replace('\\', '/').rstrip('/') == folder
                 or (entry.get('directoryLabel') or '').replace('\\', '/').startswith(folder + '/')]
        if not loose:
            sys.exit(f"{zip_name} is not in the dataset {DATASET_DOI}, and neither are the files of {folder}")
        print(f"2  {zip_name} was unpacked by Dataverse: downloading its {len(loose)} files into {folder}")
        for entry in loose:
            data_file = entry['dataFile']
            name = data_file.get('originalFileName') or data_file['filename']
            path = os.path.join(PACKAGE_DIR, entry['directoryLabel'], name)
            download(data_file, path, name)
            if md5_of(path) != data_file.get('md5'):
                sys.exit(f"{name}: wrong checksum after the download; run this code again")
        unpacked_by_dataverse.append(zip_name)


# %% Section 3 — checksum check and unpacking
"""
Every zip is checked against its MD5 checksum before it is unpacked, and every file in it must
land inside this folder. Files that are already there are replaced by the ones in the zip.
"""
failed = []
for zip_name in wanted:
    if zip_name in unpacked_by_dataverse:
        print(f"3  {zip_name}: files downloaded one by one, every checksum OK")
        continue
    zip_path = os.path.join(DOWNLOAD_DIR, zip_name)
    if md5_of(zip_path) != expected_md5[zip_name]:
        print(f"3  {zip_name}: WRONG CHECKSUM, not unpacked (delete it and run this code again)")
        failed.append(zip_name)
        continue
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        for member in members:
            destination = os.path.realpath(os.path.join(PACKAGE_DIR, member.filename))
            if os.path.commonpath([destination, os.path.realpath(PACKAGE_DIR)]) != os.path.realpath(PACKAGE_DIR):
                sys.exit(f"{zip_name}: {member.filename} would land outside the package; stopped")
        archive.extractall(PACKAGE_DIR)
    print(f"3  {zip_name}: checksum OK, {len(members)} files unpacked")
    if not KEEP_ZIPS:
        os.remove(zip_path)

if failed:
    sys.exit(f"{len(failed)} zips have the wrong checksum: {', '.join(failed)}")
print("   done: the data are in place, and the codes can be run (see README.md)")
