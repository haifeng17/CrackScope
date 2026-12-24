"""回归检查。使用临时目录，不改写已交付结果。"""
from main import *
import tempfile,shutil
def check():
    if not NAMES:
        raise SystemExit('请先准备 DeepCrack 数据并运行 dataset.py 与 evaluate.py。')
    bar=np.zeros((120,240),bool)
    bar[50:60,20:220]=1
    assert geometry(bar)[1]['width50_px']==10
    assert geometry(np.eye(100,dtype=bool))[1]['length_px']==140.01
    assert geometry(~np.ones_like(bar))[1]['length_px']==0
    w=tk.Tk()
    w.withdraw()
    app=App(w)
    w.update()
    messagebox.showinfo=lambda *args:None
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)
        for i,name in enumerate(NAMES):
            app.combo.current(i)
            app.demo()
            record=json.loads((ROOT/'reports'/name/'metrics.json').read_text())
            assert abs(app.output[1]['f1']-record['f1'])<1e-5
        for v in app.mapping:
            app.view.set(v)
            app.draw()
        app.method.set('blackhat')
        app.reset()
        assert app.output[1]['method']=='blackhat'
        app.method.set('unet')
        app.reset()
        app.scale.set('0.5')
        app.process()
        assert app.output[1]['length_mm']==app.output[1]['length_px']*.5
        filedialog.askdirectory=lambda **kwargs:str(target)
        app.save()
        assert len(list(next(target.glob('Crack_*')).iterdir()))==8
        folder=target/'输入'
        folder.mkdir()
        shutil.copyfile(SAMPLES/(name+'.jpg'),folder/'测试.jpg')
        (folder/'bad.jpg').write_bytes(b'bad image')
        app.load(folder/'测试.jpg')
        assert 'f1' not in app.output[1]
        seq=iter([str(folder),str(target)])
        filedialog.askdirectory=lambda **kwargs:next(seq)
        app.batch()
        w.after(1600,w.quit)
        w.mainloop()
        rows=list(csv.DictReader(next(target.glob('*/batch.csv')).open(encoding='utf-8-sig')))
        assert len(rows)==2 and sum(bool(r.get('error')) for r in rows)==1
    w.destroy()
    print('PASS: geometry, 8 samples, views, method, scale, export, batch and unreadable image')
if __name__=='__main__':check()

