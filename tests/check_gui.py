"""Actual Tk window smoke and captures, run under a display (e.g. Xvfb)."""
import pathlib,sys,tempfile,tkinter as tk,json,time
from PIL import ImageGrab
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'tools'))
import academy,academy_workspace as aw,studio_gui

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        work=aw.Workspace(pathlib.Path(td)/'fixture.skmind','fixture-test-passphrase',create=True);root=tk.Tk();app=studio_gui.StudioGUI(root,work);root.geometry('1080x760+10+10');root.update()
        def click(label):
            def walk(w):
                for child in w.winfo_children():
                    if isinstance(child,tk.Button) and child.cget('text')==label:return child
                    found=walk(child)
                    if found:return found
            button=walk(root);assert button is not None,label;button.invoke();root.update()
        def capture(name):
            root.update_idletasks();root.update();x,y=root.winfo_rootx(),root.winfo_rooty();ImageGrab.grab(bbox=(x,y,x+root.winfo_width(),y+root.winfo_height())).save(out/name)
        app.choice.set('gcd');click('Generate challenge');app.answer.insert(0,json.dumps(academy.solve(work.state['pending'])));click('Verify answer');assert len(work.state['practice'])==1
        click('Generate challenge');capture('academy.png')
        app.tabs.select(app.teach_tab);app.consent.set(True);click('Verify & learn');assert len(work.state['demonstrations'])==1;capture('teach.png')
        app.tabs.select(app.lab);click('Generate & verify proof');capture('research.png')
        app.tabs.select(app.media);capture('memory.png');app.tabs.select(app.chat);click('Ask SkellMind');deadline=time.monotonic()+5
        while app.busy and time.monotonic()<deadline:root.update();time.sleep(.02)
        assert not app.busy and '16' in app.output.get('1.0','end');capture('ask.png')
        root.geometry('850x650+10+10');app.tabs.select(app.learn);capture('compact.png');assert 'CHALLENGE READY' in app.output.get('1.0','end');app.canvases[str(app.learn)].yview_moveto(1);root.update();assert app.canvases[str(app.learn)].yview()[0]>0;capture('compact-scrolled.png');assert app.output.winfo_height()>80 and app.output.winfo_rooty()+app.output.winfo_height()<=root.winfo_rooty()+root.winfo_height();root.destroy()
    print('PASS actual graphical window, challenge, answer, verified teaching, proof, exact chat; 7 captures')
if __name__=='__main__':run(pathlib.Path(sys.argv[1]))
