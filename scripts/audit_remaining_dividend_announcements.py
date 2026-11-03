"""Scope one obsolete event out and attach traceable issuer-announcement findings."""
import argparse,json,hashlib
from pathlib import Path
from certalpha.daily_sim_campaign import verified,save_new,sha
from certalpha.evaluation_protocol import content_hash


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--package',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    src=Path(a.package);package=verified(src);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    excluded=['600887','1995','2','1']
    matches=[r for r in package['rejected'] if r['event_key']==excluded]
    if len(matches)!=1:raise ValueError('expected one exact 1995 event to exclude')
    body={k:v for k,v in package.items() if k!='sha256'}
    body['rejected']=[r for r in package['rejected'] if r['event_key']!=excluded]
    body['source_rows']-=1;body['rejected_rows']-=1
    from collections import Counter
    body['reason_counts']=dict(sorted(Counter(reason for row in body['rejected'] for reason in row['reasons']).items()))
    body.update({'status':'BLOCKED','scope_exclusions':[{'event_key':excluded,
        'reason':'User-requested exclusion for the 2022-02-01 onward cash-only-start development replay; record date 1995-12-31 precedes this account inception. Original event dates remain inconsistent; no global deletion.',
        'account_inception':'2022-02-01','opening_inventory':'empty','source_identity':matches[0]['source_ref']}],
        'parent_package_sha256':sha(src),'scope':'development replay starting 2022-02-01 with empty opening inventory only'})
    body['sha256']=content_hash(body)
    (out/'scoped_settlement_package.json').write_text(json.dumps(body,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    records=[
      {'id':['000792','2019','3','1'],'original':'https://static.cninfo.com.cn/finalpage/2020-03-25/1207399015.PDF',
       'related_exchange_notice':'https://disc.static.szse.cn/download/disc/disk02/finalpage/2020-03-27/b672d5de-dc10-4f9f-a749-6104520e574f.PDF',
       'finding':'重整转增股份供债权清偿及管理人处置，并非向原股东按比例派送；交易所公告说明不作除权。不得按普通送转入账。',
       'status':'ORIGINAL_FOUND_SPECIAL_RESTRUCTURING_ACCOUNTING_UNRESOLVED'},
      {'id':['000333','2021','2','1'],'original':'https://static.cninfo.com.cn/finalpage/2022-05-27/1213516434.PDF',
       'finding':'实施公告每10股派17.008943元；不以公积金转增。原始每股1.7008943与CSMAR 1.700894存在精度差；回购股差异化分配。',
       'status':'ORIGINAL_FOUND_PRECISION_AND_BONUS_EVIDENCE_REVIEW'},
      {'id':['300207','2021','2','1'],'original':None,
       'issuer_later_announcement':'https://static.cninfo.com.cn/finalpage/2024-10-30/1221559611.PDF',
       'finding':'后续公司公告追溯实施方案为每10股派0.700134元；实施公告原件尚未定位。',
       'status':'IMPLEMENTATION_ORIGINAL_NOT_YET_FOUND'},
      {'id':['300207','2022','2','1'],'original':None,
       'issuer_later_announcement':'https://static.cninfo.com.cn/finalpage/2024-10-30/1221559611.PDF',
       'finding':'后续公司公告追溯实施方案为每10股派0.800044元；实施公告原件尚未定位。',
       'status':'IMPLEMENTATION_ORIGINAL_NOT_YET_FOUND'},
      {'id':['600188','2021','2','1'],'original':'https://www.hkexnews.hk/listedco/listconews/sehk/2022/0707/2022070701149_c.pdf',
       'finding':'实施公告合计每股2.00元，包含年度1.60元和特别股利0.40元；二级数据1.60元不含特别股利。',
       'status':'ORIGINAL_FOUND_CASH_RECONCILED_SHARE_LEGS_REQUIRE_REVIEW'},
      {'id':['600188','2022','2','1'],'original_reproduced':'https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=9340052',
       'issuer_later_official':'https://static.sse.com.cn/disclosure/bond/announcement/company/c/new/2024-06-28/188613_20240628_U3P9.pdf',
       'finding':'实施公告转载显示每股4.30元=年度3.07元+特别1.23元，送红股0.5股；交易所后续发行人公告复述相同总额。原始实施公告官方文件尚未定位。',
       'status':'ORIGINAL_REPRODUCTION_FOUND_OFFICIAL_ORIGINAL_NOT_YET_FOUND'},
      {'id':['601808','2021','2','1'],'original':'https://www.hkexnews.hk/listedco/listconews/sehk/2022/0610/2022061000728_c.pdf',
       'finding':'实施公告每股0.15元=年度0.02元+特殊0.13元；二级数据0.02元只是年度部分。',
       'status':'ORIGINAL_FOUND_CASH_RECONCILED_SHARE_LEGS_REQUIRE_REVIEW'},
      {'id':['600600','2022','2','1'],'original_reproduced':'https://paper.cnstock.com/html/2023-07/07/content_1791590.htm',
       'finding':'实施公告转载每股1.80元=年度1.30元+特别0.50元；二级数据1.30元只是年度部分。官方原始文件尚未定位。',
       'status':'ORIGINAL_REPRODUCTION_FOUND_OFFICIAL_ORIGINAL_NOT_YET_FOUND'}]
    remaining={tuple(r['event_key']) for r in body['rejected']}
    if {tuple(r['id']) for r in records}!=remaining:raise ValueError('announcement inventory does not cover scoped rejected events')
    save_new(out/'announcement_audit.json',{'source_package_sha256':sha(src),
        'scope_exclusion':body['scope_exclusions'][0],'events':records,
        'unresolved_strict_events':len(body['rejected']),
        'cash_reconciliation_is_not_entitlement_or_pit_certification':True,
        'formal_evaluation_authorized':False,'formal_delta_u':None})
    print(json.dumps({'excluded':excluded,'remaining':len(body['rejected']),
        'original_implementation_found':sum(bool(r.get('original')) for r in records),
        'official_original_missing':sum(not bool(r.get('original')) for r in records)},indent=2))


if __name__=='__main__':main()
