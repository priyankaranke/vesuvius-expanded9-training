"""Export the actual submission viewer at native size and verify every RGB pixel."""
from pathlib import Path
import argparse, hashlib, json, socket, subprocess, sys, time
from PIL import Image
from submission.prepare_viewer import prepare, SID

ROOT=Path(__file__).resolve().parent
DATA_REPO='paranke/vesuvius-expanded9-training-data'
DATA_PATH='submission/PHerc0211-3305-r002-c01'
CONTRACT=json.loads((ROOT/'submission/image_contract.json').read_text())

def verify_image(path, with_bar=False):
    im=Image.open(path).convert('RGB')
    if im.size!=(CONTRACT['width'],CONTRACT['height']):
        raise ValueError('Image must be 2540 × 5560 native pixels')
    got=hashlib.sha256(im.tobytes()).hexdigest()
    wanted=CONTRACT['with_bar_rgb_sha256' if with_bar else 'original_rgb_sha256']
    if got!=wanted:
        raise ValueError(f'RGB mismatch: {got}; expected {wanted}. Do not submit this as an exact reproduction.')
    return im

def add_bar(source, output, data):
    im=verify_image(source)
    box=tuple(CONTRACT['scale_bar_box'])
    if im.crop(box).getbbox() is not None:
        raise ValueError('The calibrated bar must only occupy the original empty black margin')
    patch=Image.open(data/'scale-bar.png').convert('RGB')
    if patch.size!=(box[2]-box[0],box[3]-box[1]):raise ValueError('Invalid scale-bar asset')
    im.paste(patch,box)
    im.save(output)
    verify_image(output,with_bar=True)

def main():
    if sys.version_info < (3,11):
        raise SystemExit('Use Python 3.11 or newer for the original viewer server')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,help='Existing submission data directory; otherwise download only that subset from HF')
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    p.add_argument('--serve-only',action='store_true',help='Open the same URL yourself and click Export PNG · native')
    p.add_argument('--exported',type=Path,help='Verify an already exported viewer PNG and add the exact bar')
    p.add_argument('--port',type=int,default=8802)
    p.add_argument('--browser-channel',help='Optional installed browser channel, e.g. chrome')
    a=p.parse_args()
    if a.data:
        data=a.data.resolve()
    else:
        from huggingface_hub import snapshot_download
        data=Path(snapshot_download(DATA_REPO,repo_type='dataset',allow_patterns=[DATA_PATH+'/**']))/DATA_PATH
    a.output.mkdir(parents=True,exist_ok=True)
    basename=SID+'-legacyuv20-v1'
    original=a.output/(basename+'.png')
    with_bar=a.output/(basename+'-with-1cm-bar.png')
    if a.exported:
        add_bar(a.exported,with_bar,data);print('Verified exact RGB pixels:',with_bar);return
    project=prepare(data,a.output/'viewer-project')
    url=f'http://127.0.0.1:{a.port}/labeling-viewer-6000.html?segment={SID}&crop=crop-01&model=expanded9&mode=overlay&opacity=0.48&ct=200&range=model'
    command=[sys.executable,str(ROOT/'submission/viewer/studio.py'),'serve','--project',str(project),'--port',str(a.port)]
    if a.serve_only:
        print(url,flush=True)
        raise SystemExit(subprocess.call(command))
    from playwright.sync_api import sync_playwright
    # A fresh browser context avoids inherited localStorage display changes.
    with socket.socket() as probe:
        try:probe.bind(('127.0.0.1',a.port))
        except OSError:raise SystemExit('Port is busy; choose --port with an unused port')
    server=subprocess.Popen(command,stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if server.poll() is not None:raise RuntimeError('Viewer server exited')
            try:
                with socket.create_connection(('127.0.0.1',a.port),timeout=.2):break
            except OSError:time.sleep(.1)
        else:raise RuntimeError('Viewer server did not start')
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,channel=a.browser_channel)
            page=browser.new_page(accept_downloads=True)
            page.goto(url)
            page.locator('#loading').wait_for(state='hidden',timeout=120000)
            page.locator('#show-ruler').uncheck()
            with page.expect_download(timeout=120000) as download:
                page.locator('#export-native').click()
            download.value.save_as(original)
            browser.close()
        verify_image(original)
        add_bar(original,with_bar,data)
        print('Verified exact RGB pixels:',original,with_bar,sep='\n')
    finally:
        server.terminate();server.wait(timeout=15)

if __name__=='__main__':main()
