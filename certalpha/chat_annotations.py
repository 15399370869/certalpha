"""Session-local marginal notes and their chronological model-history projection."""
import re


def note_request(body):
    fields = {}
    for name, limit in [('id', 80), ('quote', 4096), ('question', 2000)]:
        value = body.get(name)
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f'笔记字段 {name} 无效或超过 {limit} 字符')
        fields[name] = value
    start = body.get('start')
    for name in ('before', 'after'):
        value = body.get(name, '')
        if not isinstance(value, str) or len(value) > 120:
            raise ValueError('选区前后文无效')
        fields[name] = value
    if (not re.fullmatch(r'[\w-]+', fields['id']) or type(start) is not int
            or not 0 <= start <= 2_000_000 or body.get('view') not in ('formatted', 'plain')):
        raise ValueError('笔记选区位置无效')
    return dict(fields, start=start, view=body['view'])


def with_notes(messages):
    """Insert completed marginal exchanges by save time, leaving the transcript intact."""
    notes = sorted((note for msg in messages for note in msg.get('notes', [])),
                   key=lambda note: note['ts'])
    if not notes:
        return messages
    result = []
    index = 0
    def append_note(note):
        result.extend([
            dict(id='note-q-' + note['id'], role='user', ts=note['ts'],
                 text=f"划词笔记，选中「{note['quote']}」\n{note['question']}"),
            dict(id='note-a-' + note['id'], role='assistant', ts=note['ts'], text=note['answer']),
        ])
    for msg in messages:
        while index < len(notes) and notes[index]['ts'] < msg.get('ts', ''):
            append_note(notes[index])
            index += 1
        result.append(msg)
    for note in notes[index:]:
        append_note(note)
    return result
