"""Independent-review ledger prototype, not an Execution Guard replacement.

A trusted deployment pins evaluator/input/baseline and reviewer public key
outside the researcher's writable directory. SQLite provides local transaction
isolation; it is not protection against the host administrator rewriting the DB.
No external lease, no resource dispatch, no GPU execution in this module.
"""
from __future__ import annotations
import json, sqlite3, math, time, uuid
from contextlib import contextmanager
from pathlib import Path
from .v818_engine import canonical,digest,valid_sha,exact_int,GuardError,Config

ALLOWED=frozenset(('WIDTH','HEIGHT','STEPS','GUIDANCE','SCHEDULER','SAMPLER','PRECISION','ATTENTION_BACKEND','OFFLOAD_CONFIG','FRAME_COUNT'))

class ResearchLedger:
    def __init__(self,path:Path,*,baseline:Config,input_sha:str,evaluator_sha:str,reviewer_public_key:bytes,reviewer_id:str,budget_seconds:int):
        if not valid_sha(input_sha) or not valid_sha(evaluator_sha) or not exact_int(budget_seconds,1,86400) or type(reviewer_public_key) is not bytes or len(reviewer_public_key)!=32 or not isinstance(reviewer_id,str) or not 1<=len(reviewer_id)<=80:raise GuardError('FROZEN_RESEARCH_CONTRACT')
        self.path=Path(path);self.baseline=baseline;self.input_sha=input_sha;self.evaluator_sha=evaluator_sha;self.key=reviewer_public_key;self.reviewer_id=reviewer_id;self.budget=budget_seconds
        contract=digest({'baseline':baseline.sha,'input':input_sha,'evaluator':evaluator_sha,'key':reviewer_public_key.hex(),'reviewer_id':reviewer_id,'budget_seconds':budget_seconds,'allowed':sorted(ALLOWED)})
        self.contract_sha=contract
        with self.connect() as c:
            c.execute('CREATE TABLE IF NOT EXISTS frozen (id INTEGER PRIMARY KEY CHECK(id=1), sha TEXT NOT NULL)')
            c.execute('CREATE TABLE IF NOT EXISTS experiments (id TEXT PRIMARY KEY, config_sha TEXT UNIQUE NOT NULL, researcher TEXT NOT NULL, budget INTEGER NOT NULL, state TEXT NOT NULL, artifact_sha TEXT, report_sha TEXT, review TEXT)')
            c.execute('INSERT OR IGNORE INTO frozen VALUES (1,?)',(contract,))
            if c.execute('SELECT sha FROM frozen WHERE id=1').fetchone()[0]!=contract:raise GuardError('FROZEN_CONTRACT_MISMATCH')
    @contextmanager
    def connect(self):
        c=sqlite3.connect(self.path,timeout=10,isolation_level=None)
        try:yield c
        finally:
            if c.in_transaction:c.rollback()
            c.close()
    def register(self,config:Config,researcher:str,budget:int)->dict:
        if not isinstance(researcher,str) or not 1<=len(researcher)<=80 or researcher==self.reviewer_id or not exact_int(budget,1,self.budget):raise GuardError('RESEARCHER_OR_BUDGET')
        a=self.baseline.as_dict();b=config.as_dict();changes={k for k in a if a[k]!=b[k]}
        if not changes or not changes<=ALLOWED:raise GuardError('IMMUTABLE_OR_NO_CHANGE')
        if budget>b['RESOURCE_BUDGET']['max_seconds']:raise GuardError('PER_EXPERIMENT_BUDGET')
        with self.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            if c.execute('SELECT COALESCE(SUM(budget),0) FROM experiments').fetchone()[0]+budget>self.budget:raise GuardError('TOTAL_BUDGET')
            ident=str(uuid.uuid4())
            try:c.execute('INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?)',(ident,config.sha,researcher,budget,'REGISTERED_NO_ADMISSION',None,None,None))
            except sqlite3.IntegrityError as e:raise GuardError('DUPLICATE_EXPERIMENT') from e
            c.commit()
        return {'id':ident,'config_sha256':config.sha,'status':'REGISTERED_NO_ADMISSION','changed_fields':sorted(changes),'dispatch_allowed':False}
    def attach_external_evidence(self,ident:str,artifact_sha:str,report_sha:str,*,execution_verified:bool=False):
        # An application must never treat an untrusted flag as an authorization.
        # This prototype accepts only *candidate* evidence, with no execution claim.
        if execution_verified:raise GuardError('TRUSTED_EXECUTION_RECEIPT_VERIFIER_NOT_CONNECTED')
        if not valid_sha(artifact_sha) or not valid_sha(report_sha):raise GuardError('EVIDENCE_DIGEST')
        with self.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            if c.execute("UPDATE experiments SET state='CANDIDATE_EVIDENCE',artifact_sha=?,report_sha=? WHERE id=? AND state='REGISTERED_NO_ADMISSION'",(artifact_sha,report_sha,ident)).rowcount!=1:raise GuardError('EVIDENCE_STATE')
            c.commit()
    def review_payload(self,ident:str,decision:str)->dict:
        if decision not in ('ACCEPT_CANDIDATE','REJECT_CANDIDATE'):raise GuardError('REVIEW_DECISION')
        with self.connect() as c:
            row=c.execute('SELECT config_sha,researcher,budget,state,artifact_sha,report_sha FROM experiments WHERE id=?',(ident,)).fetchone()
        if row is None or row[3]!='CANDIDATE_EVIDENCE':raise GuardError('REVIEW_STATE')
        return {'schema':1,'experiment_id':ident,'contract_sha256':self.contract_sha,'config_sha256':row[0],'researcher_id':row[1],'reserved_seconds':row[2],'input_sha256':self.input_sha,'evaluator_sha256':self.evaluator_sha,'artifact_sha256':row[4],'report_sha256':row[5],'reviewer_id':self.reviewer_id,'decision':decision,'scope':'CANDIDATE_ONLY_NO_PRODUCTION'}
    def review(self,ident:str,payload:dict,signature:bytes)->dict:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.exceptions import InvalidSignature
        if type(payload) is not dict or payload!=self.review_payload(ident,payload.get('decision')):raise GuardError('REVIEW_BINDING')
        try:Ed25519PublicKey.from_public_bytes(self.key).verify(signature,canonical(payload))
        except (InvalidSignature,ValueError,TypeError) as e:raise GuardError('REVIEW_SIGNATURE') from e
        with self.connect() as c:
            c.execute('BEGIN IMMEDIATE')
            # Bind all reviewed fields in the transaction; cannot overwrite evidence or replay review.
            if c.execute("UPDATE experiments SET state=?,review=? WHERE id=? AND state='CANDIDATE_EVIDENCE' AND config_sha=? AND artifact_sha=? AND report_sha=?",(payload['decision'],canonical({'payload':payload,'signature':signature.hex()}).decode(),ident,payload['config_sha256'],payload['artifact_sha256'],payload['report_sha256'])).rowcount!=1:raise GuardError('REVIEW_RACE_OR_REPLAY')
            c.commit()
        return {'status':payload['decision'],'production_approved':False,'execution_verified':False}
