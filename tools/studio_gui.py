"""R15 graphical local workspace. Requires Tk and an existing encrypted R15 profile."""
import argparse,getpass,json,pathlib,tkinter as tk,threading,queue
from tkinter import ttk,filedialog,messagebox
import academy,academy_workspace as aw,studio,local_media

BG='#0a100e';PANEL='#14201b';FG='#d9e8df';GREEN='#91e6ad';MUTED='#94ada0'
class StudioGUI:
    def __init__(self,root,work):
        self.root=root;self.work=work;root.title('SKELLMIND // R15 Personal Intelligence');root.geometry('1080x760');root.minsize(850,650);root.configure(bg=BG)
        style=ttk.Style(root);style.theme_use('clam');style.configure('TNotebook',background=BG,borderwidth=0);style.configure('TNotebook.Tab',background=PANEL,foreground=FG,padding=(14,10));style.map('TNotebook.Tab',background=[('selected','#28533c')]);style.configure('TFrame',background=BG);style.configure('TCombobox',fieldbackground=PANEL,background=PANEL,foreground=FG,arrowcolor=GREEN);style.map('TCombobox',fieldbackground=[('readonly',PANEL)],foreground=[('readonly',FG)])
        top=tk.Frame(root,bg=BG);top.pack(fill='x',padx=30,pady=(18,8));tk.Label(top,text='S K E L L M I N D',font=('TkDefaultFont',22,'bold'),fg=GREEN,bg=BG).pack(side='left');tk.Label(top,text='R15  /  LOCAL  /  ENCRYPTED',fg=MUTED,bg=BG,font=('TkDefaultFont',11)).pack(side='right')
        tk.Label(root,text='Learn. Verify. Discover.',font=('TkDefaultFont',15),fg=FG,bg=BG,anchor='w').pack(fill='x',padx=30)
        self.tabs=ttk.Notebook(root)
        self.learn=ttk.Frame(self.tabs);self.tabs.add(self.learn,text='Academy');self.teach_tab=ttk.Frame(self.tabs);self.tabs.add(self.teach_tab,text='Teach');self.lab=ttk.Frame(self.tabs);self.tabs.add(self.lab,text='Research');self.media=ttk.Frame(self.tabs);self.tabs.add(self.media,text='Memory');self.chat=ttk.Frame(self.tabs);self.tabs.add(self.chat,text='Ask')
        output_frame=tk.Frame(root,bg=PANEL);self.output=tk.Text(output_frame,height=6,bg=PANEL,fg=FG,insertbackground=FG,relief='flat',wrap='word',font=('TkFixedFont',11),padx=14,pady=10,state='disabled');tk.Label(root,text='NEM VA RU  •  Evidence before confidence  •  No automatic model promotion',fg=MUTED,bg=BG).pack(side='bottom',pady=(0,10));scroll=ttk.Scrollbar(output_frame,orient='vertical',command=self.output.yview);self.output.configure(yscrollcommand=scroll.set);scroll.pack(side='right',fill='y');self.output.pack(side='left',fill='both',expand=True);output_frame.pack(side='bottom',fill='x',padx=30,pady=(0,9));self.tabs.pack(fill='both',expand=True,padx=30,pady=12)
        self.canvases={};self.content={tab:self.scroll_page(tab) for tab in (self.learn,self.teach_tab,self.lab,self.media,self.chat)};self.jobs=queue.Queue();self.busy=False;self.results={};root.after(100,self.poll);root.bind_all('<MouseWheel>',self.wheel);root.bind_all('<Button-4>',self.wheel);root.bind_all('<Button-5>',self.wheel)
        self.academy_page();self.teach_page();self.research_page();self.media_page();self.chat_page();self.tabs.bind("<<NotebookTabChanged>>",self.tab_changed);self.refresh()
    def scroll_page(self,tab):
        canvas=tk.Canvas(tab,bg=BG,highlightthickness=0);self.canvases[str(tab)]=canvas;bar=ttk.Scrollbar(tab,orient='vertical',command=canvas.yview);canvas.configure(yscrollcommand=bar.set);bar.pack(side='right',fill='y');canvas.pack(side='left',fill='both',expand=True)
        body=tk.Frame(canvas,bg=BG,padx=12,pady=8);window=canvas.create_window((0,0),window=body,anchor='nw');body.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')));canvas.bind('<Configure>',lambda e:canvas.itemconfigure(window,width=e.width));return body
    def wheel(self,event):
        # Keep output scrolling independent; only scroll the current tab for its own widgets.
        if str(event.widget).startswith(str(self.output)):return
        canvas=self.canvases.get(self.tabs.select())
        if canvas and str(event.widget).startswith(str(self.tabs)):
            delta=-1 if getattr(event,'num',0)==4 else 1 if getattr(event,'num',0)==5 else -1 if event.delta>0 else 1
            canvas.yview_scroll(delta*3,'units')
    def poll(self):
        try:
            result=self.jobs.get_nowait();self.result(result,str(self.chat));self.busy=False
        except queue.Empty:pass
        self.root.after(100,self.poll)
    def ask_async(self):
        if self.busy:return {'status':'model request already running'}
        args={'prompt':self.prompt.get(),'mode':self.mode.get(),'model_port':int(self.port.get()) if self.port.get() else None};self.busy=True
        def run():
            try:self.jobs.put(studio.dispatch(studio.empty(),'ask',args))
            except Exception as exc:self.jobs.put({'error':str(exc)})
        threading.Thread(target=run,daemon=True).start();return {'status':'Working locally…'}
    def label(self,parent,text):tk.Label(parent,text=text,bg=BG,fg=FG,anchor='w',font=('TkDefaultFont',11)).pack(fill='x',pady=(5,3))
    def entry(self,parent,value=''):
        e=tk.Entry(parent,bg=PANEL,fg=FG,insertbackground=FG,relief='flat',font=('TkDefaultFont',12));e.insert(0,value);e.pack(fill='x',ipady=5);return e
    def button(self,parent,text,fn):tk.Button(parent,text=text,command=lambda:self.safe(fn),bg='#244c36',fg=FG,activebackground='#356a4b',activeforeground='white',relief='flat',padx=16,pady=5,font=('TkDefaultFont',11,'bold')).pack(anchor='w',pady=5)
    def tab_changed(self,event=None):
        self.show(self.results.get(self.tabs.select(),{'status':'Ready'}))
    def result(self,value,tab=None):
        tab=tab or self.tabs.select();self.results[tab]=value
        if tab==self.tabs.select():self.show(value)
    def show(self,value):
        self.output.config(state='normal');self.output.delete('1.0','end');self.output.insert('1.0',self.format_result(value));self.output.config(state='disabled')
    @staticmethod
    def format_result(value):
        if isinstance(value,dict):
            if 'error' in value:return 'ERROR  /  '+str(value['error'])
            if 'question' in value:return 'CHALLENGE READY\n'+value['question']+'\n'+value['answer_format']
            if 'correct' in value and 'strategy' in value:return ('VERIFIED — CORRECT' if value['correct'] else 'REVIEW — INCORRECT')+'\nSolution: '+json.dumps(value['solution'])+'\nMethod: '+value['strategy']
            if 'verified' in value and 'strategy' in value:return ('VERIFIED DEMONSTRATION — STORED' if value['verified'] else 'REJECTED — NOT STORED')+'\nExpected: '+json.dumps(value['expected'])+'\nMethod: '+value['strategy']
            if 'answer' in value and 'engine' in value:return str(value['answer'])+'\n\nEngine: '+value['engine']+('\n'+str(value['assumption']) if value.get('assumption') else '')
        return json.dumps(value,indent=2,ensure_ascii=False)
    def safe(self,fn):
        try:self.result(fn());self.refresh()
        except Exception as exc:self.result({'error':str(exc)})
    def academy_page(self):
        self.label(self.content[self.learn],'YOUR CURRICULUM  /  independent practice, not an IQ score')
        self.progress=tk.Label(self.content[self.learn],bg=PANEL,fg=FG,justify='left',anchor='w',font=('TkFixedFont',11),padx=12,pady=5);self.progress.pack(fill='x')
        self.choice=ttk.Combobox(self.content[self.learn],values=['auto',*academy.METHODS],state='readonly');self.choice.set('auto');self.choice.pack(fill='x',pady=(12,0));self.button(self.content[self.learn],'Generate challenge',self.next_question)
        self.question=tk.Label(self.content[self.learn],bg=BG,fg=GREEN,justify='left',anchor='w',wraplength=900,font=('TkDefaultFont',13,'bold'));self.question.pack(fill='x',pady=8);self.content[self.learn].bind('<Configure>',lambda e:self.question.configure(wraplength=max(200,e.width-24)),add='+')
        self.answer=self.entry(self.content[self.learn]);self.button(self.content[self.learn],'Verify answer',lambda:self.work.apply(lambda p:aw.answer(p,json.loads(self.answer.get()))))
    def next_question(self):
        k=self.choice.get();self.answer.delete(0,'end');task=self.work.apply(lambda p:aw.challenge(p,None if k=='auto' else k));return {'question':academy.question(task),'answer_format':'JSON; probability fractions in quotes'}
    def refresh(self):
        rows=aw.curriculum(self.work.state);self.progress.config(text='\n'.join(f"{r['method'].upper():<15} L{r['level']}   {r['status']:<12} recent {r['recent_correct']}/{r['recent_cases']}" for r in rows));p=self.work.state['pending'];self.question.config(text=academy.question(p) if p else 'Ready for your next verified challenge.')
    def teach_page(self):
        self.label(self.content[self.teach_tab],'Structured demonstration — independently verified, stored only on consent');self.task=self.entry(self.content[self.teach_tab],'{"method":"gcd","args":[48,18]}');self.label(self.content[self.teach_tab],'Answer (JSON)');self.teach_answer=self.entry(self.content[self.teach_tab],'6');self.label(self.content[self.teach_tab],'Source / provenance');self.source=self.entry(self.content[self.teach_tab],'my demonstration');self.consent=tk.BooleanVar(value=False);tk.Checkbutton(self.content[self.teach_tab],text='I consent to storing this verified demonstration',variable=self.consent,bg=BG,fg=FG,selectcolor=PANEL,activebackground=BG,activeforeground=FG).pack(anchor='w',pady=5);self.button(self.content[self.teach_tab],'Verify & learn',lambda:self.work.apply(lambda p:aw.teach(p,json.loads(self.task.get()),json.loads(self.teach_answer.get()),self.source.get(),self.consent.get())))
        self.label(self.content[self.teach_tab],'Existing R14 arithmetic correction');self.correction=self.entry(self.content[self.teach_tab],'Actually, 12 times 4 is 48.');self.button(self.content[self.teach_tab],'Check correction',lambda:self.work.apply(lambda p:studio.teach(p['studio'],self.correction.get(),self.source.get(),consent=self.consent.get())))
    def research_page(self):
        self.label(self.content[self.lab],'Discover a polynomial identity by interpolation (integer coefficients, constant first)');self.pa=self.entry(self.content[self.lab],'[3,1]');self.pb=self.entry(self.content[self.lab],'[-3,1]');self.button(self.content[self.lab],'Generate & verify proof',lambda:academy.discover_identity(json.loads(self.pa.get()),json.loads(self.pb.get())))
        self.label(self.content[self.lab],'Hypothesis competition: separate train, validation, holdout observations');self.obs=self.entry(self.content[self.lab],'[[[0,1],[1,2],[2,5]],[[3,10],[4,17],[5,26]],[[6,37],[7,50],[8,65]]]');self.button(self.content[self.lab],'Evaluate hypotheses',lambda:academy.hypotheses(*json.loads(self.obs.get())))
    def media_page(self):
        self.label(self.content[self.media],'Import local image or 16-bit PCM WAV descriptors. Raw media is not stored.');self.media_id=self.entry(self.content[self.media],'record-1');self.label(self.content[self.media],'Explicit evidence group');self.media_group=self.entry(self.content[self.media],'project');self.media_consent=tk.BooleanVar(value=False);tk.Checkbutton(self.content[self.media],text='I consent to local encrypted descriptor storage',variable=self.media_consent,bg=BG,fg=FG,selectcolor=PANEL,activebackground=BG,activeforeground=FG).pack(anchor='w',pady=10);self.button(self.content[self.media],'Select & import file',self.import_media);self.button(self.content[self.media],'List evidence',lambda:[{k:v for k,v in r.items() if k!='vector'} for r in self.work.state['studio']['media']]);self.button(self.content[self.media],'Remove record ID',lambda:self.work.apply(lambda p:studio.dispatch(p['studio'],'forget',{'field':'media','key':self.media_id.get()})))
    def import_media(self):
        if not self.media_consent.get():raise ValueError('explicit consent required')
        path=filedialog.askopenfilename(filetypes=[('Images and WAV','*.png *.jpg *.jpeg *.bmp *.wav')]);return self.work.apply(lambda p:local_media.attach(p['studio'],path,self.media_id.get(),self.media_group.get(),consent=True)) if path else {'cancelled':True}
    def chat_page(self):
        self.label(self.content[self.chat],'Existing exact reasoning and optional local model route. Profile data is not sent.');self.prompt=self.entry(self.content[self.chat],'What is 7 + 9?');self.mode=ttk.Combobox(self.content[self.chat],values=['auto','integer','string','text','skellenese'],state='readonly');self.mode.set('auto');self.mode.pack(fill='x',pady=8);self.label(self.content[self.chat],'Local model port (optional)');self.port=self.entry(self.content[self.chat],'');self.button(self.content[self.chat],'Ask SkellMind',self.ask_async)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=pathlib.Path);p.add_argument('--init',action='store_true');p.add_argument('--import-r14',type=pathlib.Path);a=p.parse_args();pw=getpass.getpass('Workspace passphrase: ')
    if a.init and getpass.getpass('Repeat passphrase: ')!=pw:raise ValueError('passphrases differ')
    if a.import_r14 and not a.init:raise ValueError('import only during initialization')
    work=aw.Workspace(a.workspace,pw,create=a.init,import_r14=a.import_r14);root=tk.Tk();StudioGUI(root,work);root.mainloop()
if __name__=='__main__':main()
