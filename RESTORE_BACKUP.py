"""Restore the private CertAlpha snapshot with file and archive SHA-256 verification."""
import argparse,hashlib,json,re,shutil,zipfile
from pathlib import Path,PurePosixPath

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(4*1024**2):h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('assets',type=Path);ap.add_argument('destination',type=Path)
    args=ap.parse_args();repo=Path(__file__).resolve().parent
    catalog=json.loads((repo/'BACKUP_MANIFEST.json').read_text(encoding='utf-8'))
    index={};opened=[]
    try:
        for item in catalog['archives']:
            path=args.assets/item['name']
            if path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:raise ValueError('Archive checksum mismatch: '+item['name'])
            archive=zipfile.ZipFile(path);opened.append(archive)
            for member in archive.namelist():
                if not re.fullmatch(r'blobs/[a-f0-9]{64}',member):raise ValueError('Unexpected archive member')
                index[member[6:]]=archive
        args.destination.mkdir(parents=True,exist_ok=False)
        restored={}
        for item in catalog['files']:
            rel=PurePosixPath(item['path'])
            if rel.is_absolute() or '..' in rel.parts or ':' in item['path'] or '\\' in item['path']:raise ValueError('Unsafe restore path')
            dest=args.destination/Path(*rel.parts);dest.parent.mkdir(parents=True,exist_ok=True)
            digest=item['sha256']
            if item['storage']=='git':shutil.copy2(repo/Path(*rel.parts),dest)
            elif digest in restored:shutil.copy2(restored[digest],dest)
            else:
                with index[digest].open('blobs/'+digest) as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst,4*1024**2)
                restored[digest]=dest
            if dest.stat().st_size!=item['bytes'] or sha(dest)!=digest:raise ValueError('Restored file checksum mismatch: '+item['path'])
        print(f"Restored and verified {len(catalog['files'])} files to {args.destination}")
    finally:
        for archive in opened:archive.close()

if __name__=='__main__':main()
