import unittest,tempfile,json,base64,zipfile,io
from pathlib import Path
from unittest.mock import patch
from certalpha import index_backtest as m
class Tests(unittest.TestCase):
 def test_unregistered_index(self):
  with self.assertRaises(ValueError):m.config({'universe':'fake'})
 def test_bad_dates(self):
  with self.assertRaises(ValueError):m.config({'universe':'hs300','start':'2023-01-02','end':'2023-01-01'})
 def test_bad_path(self):
  with self.assertRaises(ValueError):m.folder('../outside')
 def test_config(self):
  x=m.config({'universe':'hs300','start':'2023-01-01','end':'2023-02-01','expression':'rank(close)'})
  self.assertEqual(x['top_n'],30)
 def test_blocked_and_double_execute(self):
  with tempfile.TemporaryDirectory() as d,patch.object(m,'ROOT',Path(d)),patch.object(m.POOL,'submit') as submit:
   p=Path(d)/('idx_'+'a'*16);p.mkdir();m.write(p/'contract.json',{'fixed':1})
   m.write(p/'status.json',{'status':'BLOCKED'})
   with self.assertRaises(ValueError):m.execute(p.name,m.sha(p/'contract.json'))
   m.write(p/'status.json',{'status':'READY','cross_source':{'status':'PASS'}})
   with self.assertRaises(ValueError):m.execute(p.name,'wrong')
   m.execute(p.name,m.sha(p/'contract.json'));self.assertEqual(submit.call_count,1)
   with self.assertRaises(ValueError):m.execute(p.name,m.sha(p/'contract.json'))
 def test_export(self):
  with tempfile.TemporaryDirectory() as d,patch.object(m,'ROOT',Path(d)):
   p=Path(d)/('idx_'+'b'*16);p.mkdir();m.write(p/'status.json',{'status':'BLOCKED'})
   (p/'secret').write_text('not exported')
   x=m.api('export',{'id':p.name});z=zipfile.ZipFile(io.BytesIO(base64.b64decode(x['base64'])))
   self.assertEqual(z.namelist(),['status.json'])
if __name__=='__main__':unittest.main()
