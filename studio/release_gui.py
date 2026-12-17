"""Local graphical authoring and delivery interface for the release-first tree.

Uses the existing strict project, voice, soundtrack and export contracts. No
provider dispatch, arbitrary command interface, or local compute grant.
"""
from __future__ import annotations

import copy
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
from .identity_qc import identity_contract, verify_reference, validate_authored_appearance, VALID_VIEWS, VALID_RIGHTS
from .continuity_ledger import _identifier
from .premium_assets import resolve_asset, inspect_image
from .scene_state import state_digest
from .quality_hub import plan_targeted_retake

APPEARANCE_FIELDS = ('face_geometry','body_proportions','hair','eyes','skin','clothing',
                     'accessories','distinguishing_features','age_appearance','height_m')


class StudioWindow:
    def __init__(self, root):
        self.root = root
        root.title('Two Worlds Studio — Release First')
        root.geometry('1120x820')
        self.result = None
        self._worker = None
        self._results = queue.Queue()
        self._photo = None
        self._character_photo = None
        self._character_preview_pin = None
        self._character_snapshot = None
        self._character_refs = []
        self._character_body = None
        self.status = tk.StringVar(value='Локальный редактор. Нейросетевое исполнение заблокировано.')
        self.fields = {}
        top = ttk.Frame(root, padding=12); top.pack(fill='both', expand=True)
        ttk.Label(top, text='Two Worlds Studio', font=('TkDefaultFont', 20, 'bold')).pack(anchor='w')
        ttk.Label(top, text='Авторинг и монтаж • Compute Admission: NOT ISSUED', foreground='#9b2828').pack(anchor='w', pady=(3,8))
        self.tabs = ttk.Notebook(top); self.tabs.pack(fill='both', expand=True)
        self._project_tab(); self._character_tab(); self._first_tab(); self._audio_tab(); self._export_tab(); self._retake_tab()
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

    def _character_tab(self):
        p=self.tab('Персонажи')
        self.field(p,0,'body_id','ID тела (существующий или новый)')
        self.field(p,1,'body_version','Версия идентичности')
        self.character_buttons=self.buttons(p,2,[('load','Загрузить персонажа / новый черновик',self.load_character),('apply','Применить к реестру',self.apply_character),('verify','Проверить реестр',self.verify_character)])
        labels=('Геометрия лица','Пропорции тела','Волосы','Глаза','Кожа','Одежда','Аксессуары','Особые признаки','Возраст внешности','Рост (м)')
        appearance=ttk.Frame(p); appearance.grid(row=3,column=0,columnspan=3,sticky='ew');appearance.columnconfigure(0,weight=1);appearance.columnconfigure(1,weight=1)
        for i in range(2):
            column=ttk.Frame(appearance,padding=(0,0,8,0));column.grid(row=0,column=i,sticky='nsew');column.columnconfigure(1,weight=1)
            for row,(key,label) in enumerate(zip(APPEARANCE_FIELDS[i*5:i*5+5],labels[i*5:i*5+5])):self.field(column,row,'appearance_'+key,label)
        references=ttk.Frame(p); references.grid(row=4,column=0,columnspan=3,sticky='nsew'); p.rowconfigure(4,weight=1)
        self.reference_list=ttk.Treeview(references,columns=('file','review'),show='tree headings',height=5)
        self.reference_list.heading('#0',text='Ракурс');self.reference_list.heading('file',text='Файл');self.reference_list.heading('review',text='Отметка автора')
        self.reference_list.column('#0',width=100);self.reference_list.column('file',width=220);self.reference_list.column('review',width=100)
        self.reference_list.pack(side='left',fill='both',expand=True)
        self.reference_list.bind('<<TreeviewSelect>>',lambda _:self.invoke(self.preview_character_reference))
        self.character_image=ttk.Label(references,text='Выберите ракурс');self.character_image.pack(side='right',fill='both',expand=True,padx=6)
        self.field(p,5,'character_ref','Файл нового ракурса',kind='open')
        self.field(p,6,'character_view','Ракурс',default='front')
        self.field(p,7,'character_rights','Права (original/owned/commissioned/licensed)',default='original')
        self.field(p,8,'character_rights_note','Описание происхождения')
        self.ref_buttons=self.buttons(p,9,[('add','Добавить черновой ракурс',self.add_character_reference),('remove','Убрать выбранный ракурс',self.remove_character_reference),('review','Записать ручную отметку',self.review_character_reference)])
        self.author_review=tk.BooleanVar(value=False);ttk.Checkbutton(p,text='Я просмотрел выбранный ракурс и подтверждаю права и авторскую приёмку',variable=self.author_review).grid(row=10,column=0,columnspan=3,sticky='w')
        ttk.Label(p,text='Новые ракурсы unreviewed. Ручная отметка — декларация автора, не независимая визуальная проверка. Новая версия не перепривязывает сцены автоматически.',wraplength=950).grid(row=11,column=0,columnspan=3,sticky='w')

    def _character_clear_preview(self):
        self._character_photo=None;self._character_preview_pin=None;self.author_review.set(False); self.character_image.configure(image='',text='Выберите ракурс')

    def _character_refresh_refs(self):
        self._character_clear_preview()
        self.reference_list.delete(*self.reference_list.get_children())
        for i,ref in enumerate(self._character_refs):
            self.reference_list.insert('', 'end',iid=str(i),text=ref['view'],values=(ref['file'],ref['review_status']))

    def _registry_data(self):
        reg=self.text_json(self.registry)
        if type(reg) is not dict or type(reg.get('schema')) is not int or reg['schema']!=1 or type(reg.get('bodies')) is not dict:
            raise ValueError('CHARACTER_REGISTRY_SCHEMA')
        return reg

    def load_character(self):
        self._character_snapshot=None; self._character_body=None;self._character_refs=[];self._character_refresh_refs()
        registry=self._registry_data(); body_id=_identifier(self.get('body_id'),'body')
        body=registry['bodies'].get(body_id,{})
        if type(body) is not dict or type(body.get('references',[])) is not list or type(body.get('appearance',{})) is not dict:
            raise ValueError('CHARACTER_BODY_SCHEMA')
        refs=copy.deepcopy(body.get('references',[]))
        for ref in refs:
            if type(ref) is not dict or not {'file','view','sha256','review_status','rights','rights_note'}<=ref.keys():
                raise ValueError('CHARACTER_REFERENCE_SCHEMA')
        self.fields['body_version'].set(body.get('version',''))
        for key in APPEARANCE_FIELDS:self.fields['appearance_'+key].set(str(body.get('appearance',{}).get(key,'')))
        self._character_snapshot=state_digest(registry);self._character_body=body_id;self._character_refs=refs;self._character_refresh_refs()
        return {'status':'CHARACTER_FORM_LOADED' if body else 'CHARACTER_DRAFT_LOADED','body_id':body_id,'references':len(refs),'visual_identity_verified':False}

    def _character_loaded_registry(self):
        reg=self._registry_data()
        if self._character_snapshot!=state_digest(reg) or self._character_body!=self.get('body_id'):
            raise ValueError('CHARACTER_FORM_STALE_RELOAD')
        return reg

    def add_character_reference(self):
        self._character_loaded_registry(); root=project.private_directory(self.path('assets'))
        path=self.path('character_ref');view=self.get('character_view');rights=self.get('character_rights');note=self.get('character_rights_note')
        if view not in VALID_VIEWS or rights not in VALID_RIGHTS or not 8<=len(note)<=1000:
            raise ValueError('CHARACTER_REFERENCE_METADATA')
        if any(p.is_symlink() for p in (path,*path.parents)) or not path.is_relative_to(root):
            raise ValueError('CHARACTER_REFERENCE_PRIVATE_PATH')
        name=path.relative_to(root).as_posix();physical=resolve_asset(root,name);stats=inspect_image(physical)
        if any(r['sha256']==stats['sha256'] or r['file']==name for r in self._character_refs):raise ValueError('CHARACTER_DUPLICATE_REFERENCE')
        self._character_refs.append({'file':name,'view':view,'sha256':stats['sha256'],'review_status':'unreviewed','rights':rights,'rights_note':note})
        self._character_refresh_refs();return {'status':'CHARACTER_REFERENCE_DRAFT_ONLY','sha256':stats['sha256'],'review_status':'unreviewed','visual_identity_verified':False}

    def _selected_reference(self):
        selected=self.reference_list.selection()
        if len(selected)!=1:raise ValueError('CHARACTER_SELECT_REFERENCE')
        return int(selected[0])

    def remove_character_reference(self):
        self._character_loaded_registry();del self._character_refs[self._selected_reference()];self._character_refresh_refs()
        return {'status':'CHARACTER_REFERENCE_REMOVED_FROM_FORM_ONLY','physical_files_deleted':False}

    def preview_character_reference(self):
        self._character_clear_preview()
        if not self.reference_list.selection():return None
        self._character_loaded_registry();root=project.private_directory(self.path('assets'));ref=self._character_refs[self._selected_reference()]
        checked=verify_reference(ref,root,strict=False);path=resolve_asset(root,ref['file'])
        with Image.open(path) as image:
            image.load();image.thumbnail((260,240));photo=ImageTk.PhotoImage(image.copy(),master=self.root)
        if sha256(path)!=checked['sha256']:raise ValueError('CHARACTER_REFERENCE_CHANGED')
        self._character_photo=photo;self._character_preview_pin=(self._selected_reference(),checked['sha256']);self.character_image.configure(image=photo,text='')
        return {'status':'CHARACTER_REFERENCE_PREVIEW','reference':checked,'visual_identity_verified':False}

    def review_character_reference(self):
        self._character_loaded_registry();idx=self._selected_reference();ref=self._character_refs[idx]
        if not self.author_review.get() or self._character_preview_pin!=(idx,ref['sha256']) or self._character_photo is None:
            raise ValueError('CHARACTER_EXPLICIT_VIEW_REVIEW_REQUIRED')
        root=project.private_directory(self.path('assets'))
        reviewed={**ref,'review_status':'approved'}
        verify_reference(reviewed,root,strict=True)
        self._character_refs[idx]=reviewed;self._character_refresh_refs()
        return {'status':'AUTHOR_DECLARED_REFERENCE_APPROVAL_DRAFT','review_status':'approved','sha256':reviewed['sha256'],'reviewer_identity_verified':False,'visual_identity_verified':False,'dispatch_allowed':False}

    def apply_character(self):
        reg=self._character_loaded_registry();body_id=self._character_body;old=reg['bodies'].get(body_id,{})
        version=_identifier(self.get('body_version'),'version')
        app={k:self.get('appearance_'+k) for k in APPEARANCE_FIELDS};app['height_m']=float(app['height_m']);app=validate_authored_appearance(app)
        refs=copy.deepcopy(self._character_refs);root=project.private_directory(self.path('assets'))
        if len({r['sha256'] for r in refs})!=len(refs):raise ValueError('CHARACTER_DUPLICATE_REFERENCE')
        for ref in refs:
            if ref['view'] not in VALID_VIEWS or ref['review_status'] not in ('approved','unreviewed') or ref['rights'] not in VALID_RIGHTS or len(ref['rights_note'].strip())<8:
                raise ValueError('CHARACTER_REFERENCE_METADATA')
            verify_reference(ref,root,strict=ref['review_status']=='approved')
        body={**old,'version':version,'appearance':app,'references':refs}
        if old and body!=old and version==old.get('version'):raise ValueError('CHARACTER_NEW_VERSION_REQUIRED')
        reg['bodies'][body_id]=body
        complete={'front','profile','three_quarter','full_body'}<={r['view'] for r in refs if r['review_status']=='approved'} and all(r['review_status']=='approved' for r in refs)
        checked=identity_contract(body_id,version,reg,root) if complete else None
        self.set_json(self.registry,reg);self._character_snapshot=state_digest(reg)
        self.scene_summary.delete(*self.scene_summary.get_children())
        return {'status':'CHARACTER_CONTRACT_CHECKED_REBIND_SCENES' if checked else 'CHARACTER_DRAFT_REQUIRES_APPROVED_REFERENCES','body_id':body_id,'version':version,'identity_sha256':checked['identity_sha256'] if checked else None,'scene_rebinding_required':True,'visual_identity_verified':False,'dispatch_allowed':False}

    def verify_character(self):
        reg=self._character_loaded_registry();body=reg['bodies'].get(self._character_body)
        if body is None:raise ValueError('CHARACTER_APPLY_FORM_FIRST')
        verified=identity_contract(self._character_body,body['version'],reg,project.private_directory(self.path('assets')))
        return {'status':'CHARACTER_REGISTRY_PHYSICAL_CONTRACT_ONLY',**verified,'dispatch_allowed':False}

    def _first_tab(self):
        p = self.tab('Первый фильм / модели')
        self.field(p,0,'reference','Утверждённый PNG',kind='open')
        self.field(p,1,'request','ID запроса','release-first-wan01')
        ttk.Label(p,text='Подключение').grid(row=2,column=0,sticky='w')
        self.fields['account']=tk.StringVar(value='primary')
        ttk.Combobox(p,textvariable=self.fields['account'],values=('primary','secondary'),state='readonly').grid(row=2,column=1,sticky='ew')
        self.first_buttons=self.buttons(p,3,[('plan','Проверить PNG и план Wan',self.first_video),('guard','Проверить блокировку запуска',self.generation_guard),('flux','Генерация FLUX',self.generation_guard),('i2v','Генерация I2V',self.generation_guard),('t2v','Генерация T2V',self.generation_guard)])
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
        self.fields['source_transfer']=tk.StringVar(value='bt709')
        ttk.Label(p,text='Цветовая характеристика исходника').grid(row=6,column=0,sticky='w')
        ttk.Combobox(p,values=('bt709','iec61966-2-1'),textvariable=self.fields['source_transfer'],state='readonly').grid(row=6,column=1,sticky='ew')
        self.silent=tk.BooleanVar(value=False); ttk.Checkbutton(p,text='Явно без звука (не для первого фильма)',variable=self.silent).grid(row=7,column=0,columnspan=3,sticky='w')
        self.export_buttons=self.buttons(p,8,[('preview','Просмотреть существующий MP4',self.preview),('export','Технический экспорт Full HD',self.start_export)])
        ttk.Label(p,text='Экспорт не удостоверяет происхождение кадров. Принимаются только файлы, ранее прошедшие отдельную проверку. Результат требует художественной приёмки.',wraplength=950).grid(row=9,column=0,columnspan=3,sticky='w')
        self.field(p,10,'montage','Манифест монтажа сцен JSON',kind='open')
        self.field(p,11,'montage_sha','SHA-256 манифеста монтажа')
        self.field(p,12,'montage_output','Новый MP4 предпросмотра',kind='save')
        self.montage_buttons=self.buttons(p,13,[('render','Собрать сцены (предпросмотр)',self.start_montage)])

    def _retake_tab(self):
        p=self.tab('Результаты / повтор сцены')
        self.field(p,0,'result_image','Локальный результат изображения',kind='open')
        self.field(p,1,'result_image_sha','Ожидаемый SHA-256 изображения')
        self.result_buttons=self.buttons(p,2,[('image','Просмотреть проверенные байты',self.preview_result_image),('state','Состояние допуска',self.compute_state)])
        self.result_image=ttk.Label(p,text='Результат не выбран');self.result_image.grid(row=3,column=0,columnspan=3,sticky='nsew');p.rowconfigure(3,weight=1)
        self._result_photo=None
        for row,name,label in [(4,'retake_previous','Прежний контракт сцены'),(5,'retake_candidate','Новый контракт сцены'),(6,'retake_defect','Запись брака'),(7,'retake_history','История попыток')]:self.field(p,row,name,label,kind='open')
        self.field(p,8,'retake_budget','Максимум попыток (1–3)',default='2')
        self.retake_buttons=self.buttons(p,9,[('plan','Проверить предложение ретейка',self.retake_plan),('run','Повторить нейросетевую сцену',self.generation_guard)])
        ttk.Label(p,text='Просмотр не доказывает происхождение изображения. Ретейк — только локальный план; UNKNOWN блокирует повтор. Доступ к живому состоянию провайдера отсутствует.',wraplength=950).grid(row=10,column=0,columnspan=3,sticky='w')

    def compute_state(self):
        return {'status':'BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED','execution_admission':'NOT_ISSUED','live_provider_state_verified':False,'dispatch_allowed':False,'scope':'LOCAL_GATE_ONLY'}

    def preview_result_image(self):
        self._result_photo=None;self.result_image.configure(image='',text='Результат не выбран')
        path=self.path('result_image');root=project.private_directory(path.parent)
        if path.is_symlink() or path.suffix.lower() not in ('.png','.jpg','.jpeg','.webp'):
            raise ValueError('RESULT_IMAGE_PATH')
        physical=resolve_asset(root,path.name); stats=inspect_image(physical);pin=self.get('result_image_sha')
        if stats['sha256']!=pin:raise ValueError('RESULT_IMAGE_DIGEST')
        with Image.open(physical) as image:
            image.load();image.thumbnail((380,360));photo=ImageTk.PhotoImage(image.copy(),master=self.root)
        if sha256(physical)!=pin:raise ValueError('RESULT_IMAGE_CHANGED')
        self._result_photo=photo;self.result_image.configure(image=photo,text='')
        return {'status':'RESULT_IMAGE_BYTES_VERIFIED','sha256':pin,'dimensions':[stats['width'],stats['height']],'neural_provenance_verified':False,'artistic_approval':False}

    def retake_plan(self):
        values=[]
        for name in ('retake_previous','retake_candidate','retake_defect','retake_history'):
            path=self.path(name);project.private_directory(path.parent);values.append(project.read_json(path))
        return plan_targeted_retake(*values,max_attempts=int(self.get('retake_budget')))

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
        self._character_snapshot=None; self._character_refs=[];self._character_refresh_refs()
        self.scene_summary.delete(*self.scene_summary.get_children())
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
        self._character_snapshot=None;self._character_refs=[];self._character_refresh_refs()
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
        project.private_directory(path.parent)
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
        source_transfer=self.get('source_transfer')
        if source_transfer not in ('bt709','iec61966-2-1'): raise ValueError('Unsupported source transfer')
        project.private_directory(out.parent)
        if out.exists() or out.with_suffix('.receipt.json').exists():
            raise FileExistsError('Destination already contains a take or its receipt')
        self.start_worker(lambda: export(source,audio,out,source_sha256=digest,audio_sha256=audio_digest,profile=profile,no_audio=silent,require_unique_adjacent_frames=True,source_transfer=source_transfer))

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
        else:
            self.result=None; self.status.set('Ошибка экспорта: '+r)
            self.output.configure(state='normal');self.output.delete('1.0','end');self.output.configure(state='disabled')

    def close(self):
        if self._worker is not None:
            self.status.set('Экспорт не завершён. Закрытие пока недоступно.'); return
        self.root.destroy()


def main():
    root=tk.Tk(); StudioWindow(root); root.mainloop(); return 0

if __name__=='__main__': raise SystemExit(main())
