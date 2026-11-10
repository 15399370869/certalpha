import base64
import io
import json
from pathlib import Path

from openpyxl import Workbook
import pytest

from certalpha.universe_import import Catalog, ImportStore, api_request, image_rows, parse_rows


@pytest.fixture
def source(tmp_path):
    path = tmp_path / 'catalog.json'
    records = [dict(code='000001', name='平安银行', exchange='SZ', aliases=['平银']),
               dict(code='600519', name='贵州茅台', exchange='SH'),
               dict(code='000002', name='万 科Ａ', exchange='SZ'),
               dict(code='600000', name='同名证券', exchange='SH'),
               dict(code='000003', name='同名证券', exchange='SZ')]
    path.write_text(json.dumps({'roster': [{**r, 'source': 'test', 'roster_asof': '2026-11-03'} for r in records]}, ensure_ascii=False), encoding='utf8')
    return path


def test_catalog_exact_pinyin_alias_and_ambiguity(source):
    catalog = Catalog(source)
    assert catalog.search('payh')[0]['canonical'] == '000001.SZ'
    assert catalog.search('贵州')[0]['canonical'] == '600519.SH'
    assert catalog.resolve('', '平银')[0] == 'READY'
    assert catalog.resolve('', '同名证券')[0] == 'AMBIGUOUS'
    assert catalog.resolve('SZ000001.SH', '')[0] == 'MARKET_CONFLICT'
    assert catalog.resolve('000001.SH', '')[0] == 'UNKNOWN_CODE'
    assert catalog.resolve('600519.SH', '平安银行')[0] == 'NAME_CONFLICT'
    assert catalog.resolve('', '贵州茅苔')[0] == 'REVIEW'
    assert catalog.resolve('', '万科A')[0] == 'READY'


@pytest.mark.parametrize('encoding', ['utf-8-sig', 'gb18030'])
def test_file_encodings_headers_and_leading_zero(encoding):
    rows = parse_rows('代码,名称\n000001,平安银行\n600519,贵州茅台'.encode(encoding), 'pool.csv')
    assert rows[0] == dict(line=2, code='000001', name='平安银行')
    assert len(rows) == 2


def test_no_header_paste_and_excel_values():
    assert [r['code'] for r in parse_rows(b'000001,600519', 'paste.txt')] == ['000001', '600519']
    assert parse_rows('000001 平安银行'.encode(), 'paste.txt')[0]['name'] == '平安银行'
    book = Workbook(); sheet = book.active
    sheet.append(['code', 'name']); sheet.append([1, '平安银行'])
    sheet['A2'].number_format = '000000'
    buf = io.BytesIO(); book.save(buf)
    assert parse_rows(buf.getvalue(), 'list.xlsx')[0]['code'] == '000001'
    sheet['A2'] = '=1+1'; buf = io.BytesIO(); book.save(buf)
    with pytest.raises(ValueError, match='公式'):
        parse_rows(buf.getvalue(), 'list.xlsx')


def test_preview_preserves_conflicts_duplicates_and_save_is_idempotent(tmp_path, source):
    store = ImportStore(tmp_path / 'store', Catalog(source))
    preview = store.preview('000001,平安银行\n000001,平安银行\n600519,平安银行'.encode(), 'pool.csv')
    assert [r['status'] for r in preview['rows']] == ['READY', 'DUPLICATE', 'NAME_CONFLICT']
    with pytest.raises(ValueError, match='候选'):
        store.save(preview['id'], [{'id': '0', 'canonical': '600519.SH'}], '试验')
    choices = [{'id': '0', 'canonical': '000001.SZ'}, {'id': '2', 'canonical': '600519.SH'}]
    first = store.save(preview['id'], choices, '试验')
    assert first == store.save(preview['id'], choices, '试验')
    assert len(store.list()) == 1
    assert not first['formal_use_allowed']
    assert first['selections'][1]['original_name'] == '平安银行'
    assert first['parser_sha256']


def test_changed_catalog_cannot_save_old_preview(tmp_path, source):
    store = ImportStore(tmp_path / 'store', Catalog(source))
    preview = store.preview(b'000001', 'pool.txt')
    source.write_text(source.read_text('utf8').replace('平安银行', '新名称'), encoding='utf8')
    with pytest.raises(ValueError, match='名录已更新'):
        ImportStore(tmp_path / 'store', Catalog(source)).save(preview['id'], [{'id': '0', 'canonical': '000001.SZ'}], '旧预览')


def test_image_is_untrusted_and_needs_explicit_review(tmp_path, source):
    from PIL import Image
    buffer = io.BytesIO(); Image.new('RGB', (10, 10)).save(buffer, format='PNG')
    class Model:
        def chat(self, system, content):
            assert content[1]['image_url']['url'].startswith('data:image/png;base64,')
            return '{"rows":[{"code":"000001","name":"平安银行"}]}'
    rows = image_rows(buffer.getvalue(), 'list.png', Model())
    preview = ImportStore(tmp_path, Catalog(source)).preview(buffer.getvalue(), 'list.png', extracted=rows)
    assert preview['rows'][0]['status'] == 'IMAGE_REVIEW'
    assert preview['rows'][0]['selected'] is None


def test_api_missing_catalog_and_invalid_payload(tmp_path, source, monkeypatch):
    monkeypatch.setenv('CERTALPHA_SECURITY_CATALOG', str(tmp_path / 'missing'))
    assert api_request('catalog', {}, tmp_path)['catalog'] is None
    monkeypatch.setenv('CERTALPHA_SECURITY_CATALOG', str(source))
    with pytest.raises(ValueError, match='编码'):
        api_request('preview', {'filename': 'a.csv', 'base64': '!'}, tmp_path)
    result = api_request('preview', {'text': '000001'}, tmp_path)
    assert result['rows'][0]['selected'] == '000001.SZ'
    with pytest.raises(ValueError, match='2 MiB'):
        parse_rows(b'1' * (2 * 1024 * 1024 + 1), 'a.txt')
    with pytest.raises(ValueError, match='2000'):
        parse_rows(('000001\n' * 2002).encode(), 'a.txt')
