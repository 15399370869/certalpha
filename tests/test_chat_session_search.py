import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlencode
from scripts import workspace_server as ws

class ChatSearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = ws.CHAT_SESSIONS_FILE
        ws.CHAT_SESSIONS_FILE = Path(self.tmp.name) / 'sessions.json'
        self.cm = ws.ChatManager()
        self.one = self.cm._session('search-a')
        self.one['title'] = '研究甲'
        self.one['group'] = '流动性'
        self.one['messages'] = [
            {'role': 'user', 'text': '开头' * 80},
            {'role': 'assistant', 'text': '深层正文独立样本 Alpha A&B+C?D'},
        ]
        self.two = self.cm._session('search-b')
        self.two['title'] = '其他研究'
    def tearDown(self):
        ws.CHAT_SESSIONS_FILE = self.old
        self.tmp.cleanup()
    def ids(self, q):
        return [row['id'] for row in self.cm.list_sessions(q)]
    def test_body_beyond_preview_and_casefold(self):
        self.assertEqual(self.ids('独立样本 ALPHA'), [self.one['id']])
        self.assertNotIn('独立样本', self.cm.list_sessions()[0]['preview'])
    def test_title_group_empty_and_no_match(self):
        for q in ['研究甲', '流动性', '研究甲 alpha']:
            self.assertEqual(self.ids(q), [self.one['id']])
        self.assertEqual(len(self.ids('  ')), 2)
        self.assertEqual(self.ids('没有此关键词'), [])
    def test_activity_uses_recorded_timestamps_without_fabricating_missing_values(self):
        self.one['messages'][0]['ts'] = '2026-11-02 09:00:00'
        self.one['messages'][1]['ts'] = '2026-11-02 10:00:00.123'
        self.one['events'] = [{'ts': '2026-11-02 10:01:00', 'type': 'notice'}, {'ts': 'invalid'}]
        rows = {row['id']: row for row in self.cm.list_sessions()}
        self.assertEqual(rows[self.one['id']]['last_activity_at'], '2026-11-02 10:01:00')
        self.assertIsNone(rows[self.two['id']]['last_activity_at'])
        self.assertNotIn('events', rows[self.one['id']])

    def test_encoded_endpoint_keeps_literal_query(self):
        handler = object.__new__(ws.Handler)
        handler.path = '/api/workspace/chat-sessions?' + urlencode({'q':'A&B+C?D'})
        handler.chats = self.cm
        results = []
        handler._json = lambda value, *args: results.append(value)
        handler._api_get('/api/workspace/chat-sessions', 'ignored')
        self.assertEqual([r['id'] for r in results[0]['sessions']], [self.one['id']])
        self.assertNotIn('messages', results[0]['sessions'][0])

if __name__ == '__main__': unittest.main()
