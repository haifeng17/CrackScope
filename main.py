"""裂缝分割、量测和批处理桌面程序。"""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from datetime import datetime
import sys
from engine import *

BG='#edf2f6'
NAVY='#11283b'
TEAL='#00786b'
FONT='Microsoft YaHei UI'
CFG=json.loads((ROOT/'settings.json').read_text())
SAMPLES=ROOT/'samples'
NAMES=json.loads((SAMPLES/'list.json').read_text()) if (SAMPLES/'list.json').is_file() else []
def label(parent,text,size=10,color=NAVY,bold=False):
    return tk.Label(parent,text=text,bg=parent['bg'],fg=color,font=(FONT,size,'bold' if bold else 'normal'))
def button(parent,t,cmd,color=TEAL):
    return tk.Button(parent,text=t,command=cmd,fg='white',bg=color,font=(FONT,10,'bold'),
                     cursor='hand2',padx=13,pady=6,relief='flat',activebackground='#146454',activeforeground='white')
def load_input(p):
    a=read(p)
    if min(a.shape[:2])<32 or max(a.shape[:2])>2048:
        raise ValueError('长宽应在 32 至 2048 像素之间')
    return a
def newdir(parent):
    return Path(parent)/datetime.now().strftime('Crack_%Y%m%d_%H%M%S_%f')

class App:
    def __init__(self,w):
        self.w=w
        w.title('裂缝图像分析系统   /   CrackScope')
        w.configure(bg=BG)
        w.geometry('1180x720')
        w.minsize(960,615)
        self.after=None
        self.img=self.truth=self.output=None
        self.cache={}
        self.method=tk.StringVar(value='unet')
        self.threshold=tk.IntVar()
        self.area=tk.IntVar()
        self.scale=tk.StringVar(value='0')
        self.view=tk.StringVar(value='轮廓叠加')
        self.mapping={'轮廓叠加':'overlay','模型响应':'response','分割掩膜':'mask','中心骨架':'skeleton','误差分析':'error','人工标注':'truth'}
        top=tk.Frame(w,bg=NAVY)
        top.pack(fill='x')
        label(top,'CrackScope',19,'#72e5c4',True).pack(side='left',padx=(22,12),pady=12)
        label(top,'裂缝分割与量化分析',13,'white',True).pack(side='left')
        for text,cmd,c in [('导出分析',self.save,TEAL),('批量处理',self.batch,'#294760'),('打开图像',self.open,'#294760')]:
            button(top,text,cmd,c).pack(side='right',padx=9)
        self.note=label(w,'',10)
        self.note.pack(side='bottom',fill='x',pady=8)
        side=tk.Frame(w,bg='white',width=226)
        side.pack(side='left',fill='y',padx=(16,0),pady=(16,0))
        side.pack_propagate(False)
        def title(t):
            label(side,t,10,NAVY,True).pack(anchor='w',padx=15,pady=(10,3))
        title('测试样本')
        self.combo=ttk.Combobox(side,state='readonly',font=(FONT,10),values=NAMES)
        self.combo.pack(fill='x',padx=15,pady=4)
        if NAMES:
            self.combo.current(0)
        else:
            self.combo.set('请打开本地图像')
            self.combo.configure(state='disabled')
        self.combo.bind('<<ComboboxSelected>>',self.demo)
        title('分割方法')
        for key,name in [('unet','轻量 U-Net'),('blackhat','形态学黑帽')]:
            tk.Radiobutton(side,text=name,variable=self.method,value=key,command=self.reset,
                font=(FONT,10),bg='white',fg=NAVY,activebackground='white').pack(anchor='w',padx=12)
        self.thlabel=label(side,'',10,NAVY,True)
        self.thlabel.pack(anchor='w',padx=15,pady=(9,1))
        def slider(v,hi):
            s=tk.Scale(side,orient='horizontal',from_=1,to=hi,variable=v,bg='white',highlightthickness=0,
                       troughcolor=BG,fg=TEAL,activebackground=TEAL,command=self.delay)
            s.pack(fill='x',padx=14)
            return s
        self.ts=slider(self.threshold,99)
        title('最小区域面积（px²）')
        slider(self.area,500)
        title('标尺（mm/px，0 表示未知）')
        entry=ttk.Entry(side,textvariable=self.scale,font=(FONT,10))
        entry.pack(fill='x',padx=15,pady=4)
        entry.bind('<Return>',self.process)
        button(side,'应用标尺与参数',self.process).pack(fill='x',padx=15,pady=(10,4))
        button(side,'恢复验证集参数',self.reset,'#37536a').pack(fill='x',padx=15,pady=4)
        main=tk.Frame(w,bg=BG)
        main.pack(side='left',expand=True,fill='both',padx=16,pady=(16,0))
        stats=tk.Frame(main,bg='white')
        stats.pack(fill='x')
        self.cells=[]
        for i in range(6):
            cell=tk.Frame(stats,bg='white')
            cell.pack(side='left',expand=True,pady=11)
            t=label(cell,'',10,'#52697c')
            t.pack()
            n=label(cell,'—',16,TEAL,True)
            n.pack()
            self.cells.append((t,n))
        bottom=tk.Frame(main,bg='white')
        bottom.pack(side='bottom',fill='x',pady=(12,0))
        self.summary=label(bottom,'',10,NAVY,True)
        self.summary.pack(anchor='w',padx=16,pady=(11,3))
        self.legend=label(bottom,'',10,'#486478')
        self.legend.pack(anchor='w',padx=16,pady=(1,11))
        self.cards=[]
        for i in range(2):
            f=tk.Frame(main,bg='white')
            f.pack(side='left',expand=True,fill='both',padx=(0,6) if not i else (6,0),pady=(12,0))
            header=tk.Frame(f,bg='white',height=49)
            header.pack(fill='x')
            header.pack_propagate(False)
            label(header,['输入图像','分析视图'][i],11,NAVY,True).pack(side='left',padx=14)
            if not i:
                self.dims=label(header,'',10,'#527080')
                self.dims.pack(side='right',padx=12)
            else:
                self.options=ttk.Combobox(header,textvariable=self.view,state='readonly',font=(FONT,10),width=12)
                self.options.pack(side='right',padx=12)
                self.options.bind('<<ComboboxSelected>>',self.draw)
            c=tk.Canvas(f,width=1,height=1,highlightthickness=0,bg='#f3f6f8')
            c.pack(expand=True,fill='both',padx=12,pady=(0,12))
            c.bind('<Configure>',self.draw)
            self.cards.append(c)
        self.reset()
        if NAMES:
            self.demo()
        else:
            self.options['values']=list(self.mapping)[:4]
            self.note.config(text='点击“打开图像”分析本地照片，或选择“批量处理”。')

    def reset(self):
        key=self.method.get()
        t,a=CFG[key]
        self.thlabel.config(text='概率阈值（%）' if key=='unet' else '黑帽响应阈值')
        self.ts.config(to=99 if key=='unet' else 255)
        self.threshold.set(round(t*100) if key=='unet' else t)
        self.area.set(a)
        self.process()

    def demo(self,*_):
        k=self.combo.get()
        self.load(SAMPLES/(k+'.jpg'),read(SAMPLES/(k+'.png'),0)>127)

    def open(self):
        p=filedialog.askopenfilename(filetypes=[('图片','*.jpg *.jpeg *.png *.bmp *.tif *.tiff')])
        if p:
            self.combo.set('')
            self.load(Path(p))

    def load(self,path,truth=None):
        try:img=load_input(path)
        except Exception as e:
            messagebox.showerror('读取失败',str(e))
            return
        self.img,self.truth,self.name=img,truth,path.name
        self.cache.clear()
        self.scale.set('0')
        self.options['values']=list(self.mapping)[:4 if truth is None else 6]
        self.view.set('轮廓叠加')
        self.dims.config(text='%d × %d px'%(img.shape[1],img.shape[0]))
        self.process()

    def params(self):
        key=self.method.get()
        t=self.threshold.get()
        scale=float(self.scale.get())
        if not np.isfinite(scale) or not 0<=scale<=10000:raise ValueError('标尺值无效')
        return key,t/100 if key=='unet' else t,self.area.get(),scale

    def delay(self,*_):
        if self.after:self.w.after_cancel(self.after)
        self.after=self.w.after(180,self.process)

    def process(self,*_):
        if self.after:self.w.after_cancel(self.after)
        self.after=None
        if self.img is None:return
        try:
            key,t,a,s=self.params()
            if key not in self.cache:
                self.cache[key]=predict(self.img) if key=='unet' else blackhat(self.img)
            self.output=results(self.img,key,t,a,self.truth,self.cache[key],s)
            views,m=self.output
            m['file']=self.name
            unit='mm' if s else 'px'
            vals=[('前景占比',f"{m['coverage_pct']:.2f}%"),('骨架长度 '+unit,f"{m['length_px']*(s or 1):.1f}"),
                  ('中位宽度 '+unit,f"{m['width50_px']*(s or 1):.2f}"),('连通区域',m['components']),
                  ('F1',f"{m['f1']:.3f}" if 'f1' in m else '—'),('IoU',f"{m['iou']:.3f}" if 'iou' in m else '—')]
            for (l,v),(name,val) in zip(self.cells,vals):l.config(text=name);v.config(text=val)
            self.summary.config(text=f"{self.name[:28]}     前景 {m['area_px']} px²     宽度 P95 {m['width95_px']*(s or 1):.2f} {unit}     "+
                (f"精确率 {m['precision']:.3f}     召回率 {m['recall']:.3f}" if 'f1' in m else '未提供标注，无法计算准确性指标'))
            self.note.config(text='长度与宽度为图像估计值。切换图像后标尺自动清零。仅用于课程研究。')
            self.draw()
        except Exception as e:
            self.output=None
            self.note.config(text='请检查输入和标尺。'+str(e)[:80])
            self.summary.config(text='当前参数无有效结果')
            for _,v in self.cells:v.config(text='—')
            for c in self.cards:c.delete('all')

    def draw(self,*_):
        if not self.output:return
        key=self.mapping[self.view.get()]
        legend={'error':'绿色为正确检出，红色为误检，蓝色为漏检。','response':'冷色到暖色表示模型响应由弱到强。','overlay':'橙色表示预测裂缝。可切换至中心骨架或分割掩膜检查细节。',
                'truth':'白色为数据集中的人工标注。','skeleton':'青色为中心骨架，橙色为分割区域。','mask':'白色为保留区域，黑色为背景。'}
        self.legend.config(text=legend[key])
        for c,k in zip(self.cards,['input',key]):
            img=self.output[0][k]
            W,H=c.winfo_width(),c.winfo_height()
            h,w=img.shape[:2]
            z=min(W/w,H/h)
            im=cv.resize(img,(max(1,int(z*w)),max(1,int(z*h))),interpolation=cv.INTER_AREA if z<1 else cv.INTER_LINEAR)
            c.photo=tk.PhotoImage(data=cv.imencode('.png',im)[1].tobytes())
            c.delete('all')
            c.create_image(W//2,H//2,image=c.photo)

    def save(self):
        self.process()
        if not self.output:return
        folder=filedialog.askdirectory()
        if folder:
            try:
                dest=newdir(folder)
                export(dest,*self.output)
                messagebox.showinfo('已保存',str(dest))
            except Exception as e:messagebox.showerror('写入失败',str(e))

    def batch(self):
        try:
            key,t,a,_=self.params()
            folder=filedialog.askdirectory(title='选择输入目录，批处理仅统计像素单位')
            if not folder:return
            paths=sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff'))
            if not paths:raise ValueError('所选目录中没有可处理的图片')
            where=filedialog.askdirectory(title='选择批量导出目录')
            if not where:return
            dest=newdir(where)
            dest.mkdir()
        except Exception as e:
            messagebox.showerror('批量处理',str(e))
            return
        pop=tk.Toplevel(self.w)
        pop.title('批量处理')
        pop.grab_set()
        status=ttk.Label(pop,text='准备处理',width=48)
        status.pack(padx=20,pady=20)
        rows=[]
        def finish():
            if rows:
                with (dest/'batch.csv').open('w',encoding='utf-8-sig',newline='') as f:
                    out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                    out.writeheader()
                    out.writerows(rows)
            pop.destroy()
            messagebox.showinfo('批处理结束',f'已处理 {len(rows)} 张，失败 {sum("error" in r for r in rows)} 张。\n{dest}')
        def step():
            if not pop.winfo_exists():return
            i=len(rows)
            if i==len(paths):return finish()
            p=paths[i]
            status.config(text=f'{i+1} / {len(paths)}    {p.name}')
            try:
                v,m=results(load_input(p),key,t,a)
                export(dest/f'{i+1:04d}',v,m)
                rows.append(dict(file=p.name,**m))
            except Exception as e:rows.append(dict(file=p.name,error=str(e)))
            self.w.after(5,step)
        button(pop,'结束并保存已完成项目',finish).pack(pady=10)
        pop.protocol('WM_DELETE_WINDOW',finish)
        step()

if __name__=='__main__':
    root=tk.Tk()
    app=App(root)
    if '--test' in sys.argv:
        def check():
            vals=[]
            for i in range(len(NAMES)):
                app.combo.current(i)
                app.demo()
                vals.append(app.output[1]['f1'])
            Path(sys.argv[-1]).write_text(json.dumps(vals))
            root.destroy()
        root.after(350,check)
    root.mainloop()

