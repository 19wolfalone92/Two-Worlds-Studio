import hashlib,json,unittest
from studio.v823_admission import build_studio_wan_intent,require_authoritative_execution

class IntentTests(unittest.TestCase):
    def test_exact_frozen_profile(self):
        x=build_studio_wan_intent('studio_test_01','primary')
        self.assertEqual((x['frames'],x['fps'],x['mode'],x['cost_microusd']),(241,24,'I2V',0))
        self.assertEqual(sum(m['size'] for m in x['model_files']),18144966705)
        self.assertEqual(x['schema'],'studio-wan-i2v-intent/v1')
        self.assertNotIn('lease',x)
    def test_aliases_and_fresh_objects(self):
        x=build_studio_wan_intent('studio_test_01','secondary')
        x['model_files'][0]['size']=0
        self.assertEqual(build_studio_wan_intent('studio_test_01','secondary')['model_files'][0]['size'],9999658848)
    def test_bad_ids(self):
        for x in ('short','x'*65,'abcdefgh\n','a/bcdefgh','a bcdefgh','Аbcdefghi',None,True,1):
            with self.subTest(x=x),self.assertRaises(ValueError):build_studio_wan_intent(x,'primary')
    def test_bad_alias(self):
        for x in ('','unknown','Primary',None,1,True):
            with self.subTest(x=x),self.assertRaises(ValueError):build_studio_wan_intent('studio_test_01',x)
    def test_gate_still_denies_after_build(self):
        for alias in ('primary','secondary'):
            build_studio_wan_intent('studio_test_01',alias)
            with self.assertRaisesRegex(RuntimeError,'BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED'):require_authoritative_execution()
    def test_original_custom_exception_preserved(self):
        with self.assertRaisesRegex(ValueError,'BLOCKED_AUTHORITATIVE_COMPUTE_LEASE_REQUIRED'):require_authoritative_execution(ValueError)
if __name__=='__main__':unittest.main()
