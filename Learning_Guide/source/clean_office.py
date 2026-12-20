"""Remove personal traces that Word and Excel add when they save a file.

    python clean_office.py <file.docx|file.xlsx> ...

Word and Excel write the Office user name into "last modified by", and Excel writes the folder it saved in
(absPath) into the workbook. Both are replaced or removed; every other part of the file is copied unchanged.
Run it after finish_docx.ps1 and finish_workbook.ps1.
"""
import os
import re
import sys
import zipfile

NAME = 'ShapeVision AI project'


def clean(path):
    tmp = path + '.tmp'
    changes = []
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, 'w') as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == 'docProps/core.xml':
                text = data.decode('utf-8')
                new = re.sub(r'<cp:lastModifiedBy>.*?</cp:lastModifiedBy>', f'<cp:lastModifiedBy>{NAME}</cp:lastModifiedBy>', text)
                if new != text:
                    changes.append('last modified by')
                data = new.encode('utf-8')
            elif info.filename == 'xl/workbook.xml':
                text = data.decode('utf-8')
                new = re.sub(r'<mc:AlternateContent[^>]*>\s*<mc:Choice Requires="x15">\s*<x15ac:absPath[^>]*/>\s*</mc:Choice>\s*</mc:AlternateContent>', '', text)
                if new != text:
                    changes.append('absPath')
                assert 'absPath' not in new
                data = new.encode('utf-8')
            dst.writestr(info, data, compress_type=info.compress_type)
    os.replace(tmp, path)
    print(os.path.basename(path), 'cleaned:', ', '.join(changes) or 'nothing to change')


if __name__ == '__main__':
    for p in sys.argv[1:]:
        clean(p)
