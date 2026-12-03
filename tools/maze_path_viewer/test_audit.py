"""Regression tests for scientific validity labels, independent of UI rendering."""
import unittest
from build import audit, shortest, infer_settings, output_token_count


def maze(grid):
    start = next([r,c] for r,row in enumerate(grid) for c,v in enumerate(row) if v == 3)
    goal = next([r,c] for r,row in enumerate(grid) for c,v in enumerate(row) if v == 4)
    distance,_ = shortest(grid,start,goal)
    return dict(grid=grid, rows=len(grid),cols=len(grid[0]),start=start,goal=goal,distance=distance)


def prediction(path, reachable=True):
    return dict(grid_size=[2,2],start_found=True,goal_found=True,reachable=reachable,
        shortest_path_length=len(path) if reachable else None,path=list(path),
        confidence='high',image_ambiguity='none')


class AuditTests(unittest.TestCase):
    def test_gemini_efforts_remain_distinct(self):
        for effort in ('low', 'medium', 'high'):
            request = {'generationConfig': {'maxOutputTokens': 32768, 'thinkingConfig': {'thinkingLevel': effort}}}
            settings = infer_settings(request, 'gemini4_run')
            self.assertEqual(settings['effort'], effort)
            self.assertEqual(settings['cap'], 32768)
        self.assertEqual(infer_settings({'generationConfig': {}}, 'legacy')['effort'], 'provider default')

    def test_output_tokens_include_gemini_thinking_without_double_counting(self):
        self.assertEqual(output_token_count({'candidatesTokenCount': 100, 'thoughtsTokenCount': 900}), 1000)
        self.assertEqual(output_token_count({'candidatesTokenCount': 100}), 100)
        self.assertEqual(output_token_count({'output_tokens': 1000, 'output_tokens_details': {'reasoning_tokens': 900}}), 1000)

    def test_service_tiers_do_not_replace_standard_results(self):
        request = {'reasoning': {'effort': 'low'}, 'max_output_tokens': 8192}
        self.assertEqual(infer_settings(request, 'standard')['protocol'], 'Image benchmark')
        request['service_tier'] = 'ultrafast'
        self.assertEqual(infer_settings(request, 'ultrafast')['protocol'], 'Image benchmark (ultrafast service tier)')

    def test_alternative_shortest_paths(self):
        m=maze([[3,0],[0,4]])
        for path in ('RD','DR'):
            self.assertTrue(audit(prediction(path),m)['answer_valid'])
        self.assertEqual(shortest(m['grid'],m['start'],m['goal']),(2,2))

    def test_wall_and_trap_collisions(self):
        for block in (1,2):
            out=audit(prediction('RD'),maze([[3,block],[0,4]]))
            self.assertFalse(out['answer_valid'])
            self.assertEqual(out['first_bad']['step'],1)
            self.assertEqual(out['points'],[[0,0],[0,1],[1,1]])

    def test_out_of_bounds(self):
        out=audit(prediction('URDD'),maze([[3,0],[0,4]]))
        self.assertFalse(out['path_valid'])
        self.assertEqual(out['first_bad']['reason'],'Leaves grid')

    def test_nonshortest_route(self):
        out=audit(prediction('RLRD'),maze([[3,0],[0,4]]))
        self.assertFalse(out['answer_valid'])
        self.assertIn('not shortest',out['reasons'][0])

    def test_wrong_length_does_not_invalidate_geometry(self):
        p=prediction('RD');p['shortest_path_length']=3
        out=audit(p,maze([[3,0],[0,4]]))
        self.assertTrue(out['path_valid'])
        self.assertFalse(out['answer_valid'])

    def test_unreachable_vs_false_no_path(self):
        p=prediction('',False)
        self.assertTrue(audit(p,maze([[3,1],[1,4]]))['answer_valid'])
        self.assertFalse(audit(p,maze([[3,0],[0,4]]))['answer_valid'])

    def test_malformed_direction_and_absent_output(self):
        m=maze([[3,0],[0,4]])
        p=prediction('RD');p['path']=[{}]
        self.assertFalse(audit(p,m)['answer_valid'])
        self.assertEqual(audit(None,m)['status'],'no_output')
        self.assertEqual(audit(None,m,error=True)['status'],'error')


if __name__=='__main__':
    unittest.main()
