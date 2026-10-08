"""Read measured TIFF regions with HTTP ranges; never synthesize missing planes."""
import io
import requests
import numpy as np
import tifffile


class HTTPRange(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.pos = 0
        r = self.session.get(url, headers={'Range': 'bytes=0-7'}, timeout=60)
        r.raise_for_status()
        if r.status_code != 206:
            raise ValueError('Server must honor byte ranges')
        self.size = int(r.headers['Content-Range'].split('/')[-1])
        self.bytes_read = len(r.content)

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, size=-1):
        size = min(self.size-self.pos, size if size >= 0 else self.size)
        if size <= 0: return b''
        start = self.pos
        for attempt in range(3):
            r = self.session.get(self.url, headers={'Range': f'bytes={start}-{start+size-1}'}, timeout=120)
            if r.status_code == 206 and len(r.content) == size: break
            if attempt == 2:
                r.raise_for_status()
                raise IOError('Incomplete or unsupported byte range')
        self.pos += size
        self.bytes_read += size
        return r.content

    def readinto(self, buffer):
        data = self.read(len(buffer)); buffer[:len(data)] = data; return len(data)


def inspect(url):
    remote = HTTPRange(url)
    with tifffile.TiffFile(remote) as tf:
        p = tf.pages[0]
        result = dict(shape=p.shape, dtype=str(p.dtype), compression=int(p.compression),
                      tiled=p.is_tiled, rowsperstrip=p.rowsperstrip,
                      strips=len(p.dataoffsets), first_offset=p.dataoffsets[0],
                      first_bytes=p.databytecounts[0], total_bytes=remote.size,
                      contiguous=p.is_contiguous)
    result['fetched_bytes'] = remote.bytes_read
    return result


if __name__ == '__main__':
    import sys, json
    print(json.dumps(inspect(sys.argv[1])))
