"""Local graphical authoring and delivery interface for the release-first tree.

Uses the existing strict project, voice, soundtrack and export contracts. No
provider dispatch, arbitrary command interface, or local compute grant.
"""
from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk
from . import release_project as project
from .landscape_master import export, EXPORT_PROFILES
from .release_gate import sha256
from .voice_engine import VoiceRequest, route
from .v823_admission import require_authoritative_execution


class StudioWindow:
    def __init__(self, root):
        self.root = root
        root.title('Two Worlds Studio — Release First')
        root.geometry('1120x820')
        self.result = None
        self._worker = None
        self._results = queue.Queue()
        self._photo = None
        self.status = tk.StringVar(value='Локальный редактор. Нейросетевое исполнение заблокировано.')
        self.fields = {}
        top = ttk.Frame(root, padding=12); top.pack(fill='both', expand=True)
        ttk.Label(top, text='Two Worlds Studio', font=('TkDefaultFont', 20, 'bold')).pack(anchor='w')
        ttk.Label(top, text='Авторинг и монтаж • Compute Admission: NOT ISSUED', foreground='#9b2828').pack(anchor='w', pady=(3,8))
        self.tabs = ttk.Notebook(top); self.tabs.pack(fill='both', expand=True)
        self._project_tab(); self._first_tab(); self._audio_tab(); self._export_tab()
        ttk.Label(top, textvariable=self.status, wraplength=1040).pack(fill='x', pady=(8,3))
        self.output = tk.Text(top, height=8, wrap='word', state='disabled'); self.output.pack(fill='x')
        root.protocol('WM_DELETE_WINDOW', self.close)

    def tab(self, label):
        frame = ttk.Frame(self.tabs, padding=10); self.tabs.add(frame, text=label); frame.columnconfigure(1, weight=1); return frame

    def field(self, frame, row, name, label, default='', kind=None):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', padx=(0,8), pady=3)
        v = tk.StringVar(value=default); self.fields[name] = v
        ttk.Entry(frame, textvariable=v).grid(row=row, column=1, sticky='ew', pady=3)
        if kind:
            def choose():
                options = {'parent': self.root}
                if kind == 'dir': p = filedialog.askdirectory(**options)
                elif kind == 'save': p = filedialog.asksaveasfilename(**options)
                else: p = filedialog.askopenfilename(**options)
                if p: v.set(p)
            ttk.Button(frame, text='Выбрать…', command=choose).grid(row=row, column=2, padx=4)
        return v

    def editor(self, parent, label):
        frame = ttk.LabelFrame(parent, text=label, padding=4)
        frame.pack(side='left', fill='both', expand=True, padx=3)
        field = tk.Text(frame, width=48, height=13, wrap='none', undo=True)
        bar = ttk.Scrollbar(frame, orient='vertical', command=field.yview); field.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y'); field.pack(fill='both', expand=True)
        return field

    def buttons(self, frame, row, buttons):
        bar = ttk.Frame(frame); bar.grid(row=row, column=0, columnspan=3, sticky='ew', pady=5)
        result = {}
        for name, label, action in buttons:
            b = ttk.Button(bar, text=label, command=lambda f=action: self.invoke(f)); b.pack(side='left', padx=3)
            result[name] = b
        return result

    def _project_tab(self):
        p = self.tab('Проект и сцены')
        self.field(p, 0, 'episode', 'Сценарий JSON', kind='open')
        self.field(p, 1, 'registry', 'Реестр персонажей JSON', kind='open')
        self.field(p, 2, 'assets', 'Приватная папка материалов', kind='dir')
        self.field(p, 3, 'project', 'Файл новой / сохранённой ревизии', kind='save')
        self.field(p, 4, 'project_sha', 'Ожидаемый SHA-256 ревизии')
        self.project_buttons = self.buttons(p, 5, [('load','Загрузить исходники',self.load_sources),('validate','Проверить сцены',self.validate_project),('save','Сохранить новую ревизию',self.save),('open','Открыть по SHA-256',self.reopen)])
        editors = ttk.Frame(p); editors.grid(row=6,column=0,columnspan=3,sticky='nsew'); p.rowconfigure(6,weight=1)
        self.episode = self.editor(editors,'Сценарий / Scene State / камера / свет / движение')
        self.registry = self.editor(editors,'Идентичность / персонажи')
        self.scene_summary = ttk.Treeview(p,columns=('duration','camera','mode'),show='tree headings',height=4)
        self.scene_summary.heading('#0',text='Сцена'); self.scene_summary.heading('duration',text='Секунды'); self.scene_summary.heading('camera',text='Кадры камеры'); self.scene_summary.heading('mode',text='Статус')
        self.scene_summary.grid(row=7,column=0,columnspan=3,sticky='ew',pady=4)

    def _first_tab(self):
        p = self.tab('Первый фильм / модели')
        self.field(p,0,'reference','Утверждённый PNG',kind='open')
        self.field(p,1,'request','ID запроса','release-first-wan01')
        ttk.Label(p,text='Подключение').grid(row=2,column=0,sticky='w')
        self.fields['account']=tk.StringVar(value='primary')
        ttk.Combobox(p,textvariable=self.fields['account'],values=('primary','secondary'),state='readonly').grid(row=2,column=1,sticky='ew')
        self.first_buttons=self.buttons(p,3,[('plan','Проверить PNG и план Wan',self.first_video),('guard','Проверить блокировку запуска',self.generation_guard)])
        self.image=ttk.Label(p,text='Точный PNG не выбран'); self.image.grid(row=4,column=0,columnspan=3,sticky='nsew')
        p.rowconfigure(4,weight=1)
        ttk.Label(p,text='Wan I2V: 241 кадр, 24 FPS, seed 20261205, 20 шагов.\nFLUX / I2V / T2V не запускаются без действительного допуска.\nНи JSON, ни локальная квитанция не являются разрешением.',wraplength=950).grid(row=5,column=0,columnspan=3,sticky='w')

    def _audio_tab(self):
        p=self.tab('Голос и звук')
        self.field(p,0,'speaker','Персонаж','Mira')
        self.field(p,1,'lang','Язык en/ru','en')
        self.field(p,2,'style','Стиль','neutral')
        self.field(p,3,'words','Реплика','A quiet room.')
        self.field(p,4,'stem','Оригинальный WAV',kind='open')
        self.field(p,5,'stem_sha','SHA-256 WAV')
        self.field(p,6,'sound_out','Новая дорожка WAV',kind='save')
        self.audio_buttons=self.buttons(p,7,[('voice','Спланировать голос',self.voice),('sound','Собрать дорожку',self.soundtrack)])
        ttk.Label(p,text='Голос: только маршрутизация. Монтаж WAV выполняется локально; художественная приёмка отдельно.',wraplength=950).grid(row=8,column=0,columnspan=3,sticky='w')

    def _export_tab(self):
        p=self.tab('Монтаж / экспорт')
        self.field(p,0,'native','Принятый исходный MP4 (241 кадр)',kind='open')
        self.field(p,1,'native_sha','Ожидаемый SHA-256 MP4')
        self.field(p,2,'audio','Принятый WAV (10 секунд)',kind='open')
        self.field(p,3,'audio_sha','Ожидаемый SHA-256 WAV')
        self.field(p,4,'master','Новый выходной MP4',kind='save')
        ttk.Label(p,text='Профиль').grid(row=5,column=0,sticky='w'); self.fields['profile']=tk.StringVar(value='portrait-in-fhd')
        ttk.Combobox(p,values=tuple(EXPORT_PROFILES),textvariable=self.fields['profile'],state='readonly').grid(row=5,column=1,sticky='ew')
        self.silent=tk.BooleanVar(value=False); ttk.Checkbutton(p,text='Явно без звука (не для первого фильма)',variable=self.silent).grid(row=6,column=0,columnspan=3,sticky='w')
        self.export_buttons=self.buttons(p,7,[('preview','Просмотреть существующий MP4',self.preview),('export','Технический экспорт Full HD',self.start_export)])
        ttk.Label(p,text='Экспорт не удостоверяет происхождение кадров. Принимаются только файлы, ранее прошедшие отдельную проверку. Результат требует художественной приёмки.',wraplength=950).grid(row=8,column=0,columnspan=3,sticky='w')
        self.field(p,9,'montage','Манифест монтажа сцен JSON',kind='open')
        self.field(p,10,'montage_sha','SHA-256 манифеста монтажа')
        self.field(p,11,'montage_output','Новый MP4 предпросмотра',kind='save')
        self.montage_buttons=self.buttons(p,12,[('render','Собрать сцены (предпросмотр)',self.start_montage)])

    def get(self,name): return self.fields[name].get().strip()
    def path(self,name):
        value=self.get(name)
        if not value: raise ValueError(f'Заполните поле: {name}')
        return Path(value).absolute()

    @staticmethod
    def text_json(widget):
        return project.parse_json(widget.get('1.0','end-1c').encode('utf-8'))

    @staticmethod
    def set_json(widget,value):
        widget.delete('1.0','end'); widget.insert('1.0',json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))

    def show(self,report):
        self.result=report
        self.output.configure(state='normal'); self.output.delete('1.0','end')
        self.output.insert('1.0',json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)); self.output.configure(state='disabled')
        self.status.set(str(report.get('status','Локальная операция завершена')))

    def invoke(self,action):
        if self._worker is not None:
            self.status.set('Локальная операция выполняется; дождитесь завершения.'); return
        try:
            result=action()
            if result is not None: self.show(result)
        except Exception as exc:
            self.result=None; self.status.set(f'Ошибка: {exc}')
            self.output.configure(state='normal'); self.output.delete('1.0','end'); self.output.configure(state='disabled')

    def load_sources(self):
        ep,reg=project.read_json(self.path('episode')),project.read_json(self.path('registry'))
        self.set_json(self.episode,ep); self.set_json(self.registry,reg)
        return {'status':'Исходники загружены; требуется проверка сцен.'}

    def summarize(self,plan):
        self.scene_summary.delete(*self.scene_summary.get_children())
        for shot in plan['director']['shots']:
            self.scene_summary.insert('', 'end', text=str(shot.get('scene',shot.get('id','Сцена'))),values=(shot.get('duration',shot.get('seconds','')),shot.get('neural_camera_plan',{}).get('frames',''),'ПЛАН'))

    def validate_project(self):
        result=project.compile_project(self.text_json(self.episode),self.text_json(self.registry),self.path('assets'))
        self.summarize(result); return {'status':'LOCAL_PROJECT_PLAN_PASS','scene_count':len(result['director']['shots']),'authored_input_sha256':result['authored_input_sha256'],'dispatch_allowed':False,'release_approved':False}

    def save(self):
        result=project.save_project(self.text_json(self.episode),self.text_json(self.registry),self.path('assets'),self.path('project'))
        self.fields['project_sha'].set(result['sha256']); return result

    def reopen(self):
        r=project.reopen_project(self.path('project'),self.path('assets'),self.get('project_sha'))
        p=r['plan']; self.set_json(self.episode,p['episode']); self.set_json(self.registry,p['identity_registry']); self.summarize(p)
        return {k:v for k,v in r.items() if k!='plan'}

    def first_video(self):
        self._photo=None; self.image.configure(image='',text='Проверенный PNG не выбран')
        ref=self.path('reference'); plan=project.first_video_plan(self.get('request'),self.get('account'),ref)
        with Image.open(ref) as image:
            image.load(); image.thumbnail((380,480)); self._photo=ImageTk.PhotoImage(image.copy(),master=self.root)
        self.image.configure(image=self._photo,text='')
        return {'status':'REFERENCE_AND_WAN_PLAN_VERIFIED_NO_LEASE','reference':plan['reference'],'native_geometry':plan['native_geometry'],'delivery':plan['delivery'],'graph_sha256':plan['graph_sha256'],'intent':plan['intent'],'dispatch_allowed':False}

    def generation_guard(self):
        require_authoritative_execution()
        # No local continuation even if a future gate changes: actual dispatch
        # needs the separately reviewed provider-boundary integration.
        raise RuntimeError('PROVIDER_DISPATCH_NOT_IMPLEMENTED_IN_LOCAL_GUI')

    def voice(self):
        return route(VoiceRequest(self.get('speaker'),self.get('words'),self.get('lang'),self.get('style')))

    def soundtrack(self):
        return project.prepare_soundtrack(self.path('stem'),self.path('sound_out'),self.get('stem_sha'))

    def preview(self):
        path=self.path('native')
        if path.suffix.lower()!='.mp4' or not path.is_file() or path.is_symlink() or sha256(path)!=self.get('native_sha'):
            raise ValueError('PREVIEW_SOURCE_DIGEST')
        if not shutil.which('ffplay'): raise RuntimeError('FFPLAY_REQUIRED')
        subprocess.Popen(['ffplay','-autoexit','-loglevel','error','-i',str(path)],stdin=subprocess.DEVNULL)
        return {'status':'LOCAL_PREVIEW_STARTED','inference_performed':False}

    def start_export(self):
        source=self.path('native'); out=self.path('master'); profile=self.get('profile'); silent=self.silent.get()
        audio=self.path('audio') if not silent else None
        if silent and (self.get('audio') or self.get('audio_sha')): raise ValueError('Clear soundtrack fields for explicit silence')
        digest=self.get('native_sha'); audio_digest=None if silent else self.get('audio_sha')
        project.private_directory(out.parent)
        if out.exists() or out.with_suffix('.receipt.json').exists():
            raise FileExistsError('Destination already contains a take or its receipt')
        self.start_worker(lambda: export(source,audio,out,source_sha256=digest,audio_sha256=audio_digest,profile=profile,no_audio=silent,require_unique_adjacent_frames=True))

    def start_montage(self):
        manifest, out, digest=self.path('montage'),self.path('montage_output'),self.get('montage_sha')
        project.private_directory(out.parent)
        if any(p.exists() or p.is_symlink() for p in (out,out.with_suffix('.json'),out.with_suffix('.srt'))):
            raise FileExistsError('MONTAGE_DESTINATION_EXISTS')
        self.start_worker(lambda: project.prepare_montage(manifest,out,digest))

    def start_worker(self, operation):
        def work():
            try: self._results.put((True,operation()))
            except Exception as e: self._results.put((False,str(e)))
        self._worker=threading.Thread(target=work,daemon=False); self._worker.start()
        self.status.set('Локальный экспорт и полная проверка MP4 выполняются.')
        self.root.after(100,self.poll)

    def poll(self):
        try: ok,r=self._results.get_nowait()
        except queue.Empty: self.root.after(100,self.poll); return
        self._worker.join(); self._worker=None
        if ok: self.show(r)
        else: self.result=None; self.status.set('Ошибка экспорта: '+r)

    def close(self):
        if self._worker is not None:
            self.status.set('Экспорт не завершён. Закрытие пока недоступно.'); return
        self.root.destroy()


def main():
    root=tk.Tk(); StudioWindow(root); root.mainloop(); return 0

if __name__=='__main__': raise SystemExit(main())
