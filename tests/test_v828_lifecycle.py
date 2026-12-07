import json, sqlite3, tempfile, unittest, warnings
from pathlib import Path
from studio.production_queue import open_queue

class LifecycleTests(unittest.TestCase):
    def test_connection_commit_rollback_close(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'q.sqlite'
            with open_queue(path) as db:
                db.execute('CREATE TABLE probe (v INTEGER)')
                db.execute('BEGIN IMMEDIATE');db.execute('INSERT INTO probe VALUES (1)')
            with self.assertRaises(sqlite3.ProgrammingError):db.execute('SELECT 1')
            with self.assertRaisesRegex(ValueError,'abort'):
                with open_queue(path) as db:
                    db.execute('BEGIN IMMEDIATE');db.execute('INSERT INTO probe VALUES (2)');raise ValueError('abort')
            with self.assertRaises(sqlite3.ProgrammingError):db.execute('SELECT 1')
            with open_queue(path) as db:self.assertEqual(db.execute('SELECT v FROM probe').fetchall(),[(1,)])
    def test_wire_schema_key_roundtrip(self):
        from studio.contracts import IdentityRegistry,VisualBible
        from pydantic import ValidationError
        inputs=[(IdentityRegistry,{'schema':1,'bodies':{'a':{'version':'one','references':[]}},'future':2}),
                (VisualBible,{'schema':1,'visual_style':'A detailed look','composition':'A detailed frame','negative':'bad','locations':{'x':'y'},'characters':{'a':{'identity_id':'a','body_name':'a','gender':'x','age':24,'body':'x','distinctive':'x','clothing':'x','seed_anchor':1,'reference_file':None}}})]
        for cls,d in inputs:
            with self.subTest(cls=cls):
                obj=cls.model_validate(d);self.assertEqual(obj.schema,1)
                self.assertEqual(obj.model_dump(),d);self.assertEqual(json.loads(obj.model_dump_json()),d)
                with self.assertRaises(ValidationError):cls.model_validate({**d,'schema':2})
