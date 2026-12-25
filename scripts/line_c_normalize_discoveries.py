"""Explicit issuer-announcement supplement; no fabricated CSMAR event identity."""
from pathlib import Path
from datetime import datetime,timezone
from certalpha.daily_sim_campaign import verified,save_new,sha
from certalpha.strict_execution_inputs import SettlementBook

ROOT=Path(__file__).resolve().parents[1]
def main():
    folder=ROOT/'certalpha_runs/parallel_abcd_20261030/C/discoveries/20261030T134211781536Z'
    evidence=verified(folder/'report.json');bycode={x['instrument']:x for x in evidence['records']}
    rows=[]
    for code,number,cash in [('300760','2026-043','1.30'),('002555','2026-051','0.10')]:
        pdf=folder/code/'implementation.pdf';source=bycode[code]
        if sha(pdf)!=source['document_sha256']:raise ValueError('issuer source changed')
        row={'event_id':'ISSUER/'+code+'/'+number,'instrument':code,'issuer_announcement_number':number,
            'issuer_document_date':'2026-10-30','supplier_announcement_date':source['index_notice_date'][:10],
            'actually_observed_at_utc':source['actual_observed_at_utc'],'announcement_date':'2026-10-30',
            'record_date':'2026-11-06','ex_date':'2026-11-09','pay_date':'2026-11-09',
            'cash_dividend_per_share':cash,'cash_tax_basis':'issuer_reported_gross',
            'holder_cash_per_share':cash,'bonus_per_share':'0','transfer_per_share':'0',
            'bonus_state':'issuer_explicit_zero','transfer_state':'issuer_explicit_zero',
            'split_numerator':1,'split_denominator':1,'share_available_date':None,
            'share_available_date_state':'not_applicable_no_share_credit',
            'source_ref':str(pdf.resolve()),'source_sha256':sha(pdf),'source_url':source['url'],
            'source_grade':'issuer_implementation_PDF_rehosted','cash_available_at':None,
            'original_csmar_rank_not_fabricated':True,'historical_available_at_inferred':False,
            'timestamp_meaning':'issuer document date, vendor display date and observed HTTP time retained separately; no date converted to arrival timestamp',
            'fields_verified_from_implementation':True}
        if code=='002555':row.update({'ex_reference_cash_adjustment_per_share':'0.0994331',
            'reference_cash_reason':'company repurchase account excluded from distribution; reference price uses full-share-capital allocation',
            'source_date_discrepancy':'issuer signed 2026-10-30, vendor labels 2026-10-31; actual bytes observed 2026-10-30 before first prospective order'})
        rows.append(row)
    book=SettlementBook(rows,'2026-11-02')
    save_new(folder/'supplemental_issuer_events.json',{'schema':'certalpha.issuer-action-supplement/v1',
        'reviewed_at_utc':datetime.now(timezone.utc).isoformat(),'rows':rows,'mechanical_SettlementBook_validation_passed':len(book.rows)==2,
        'merged_into_current_execution_package':False,'frozen_packages_modified':False,
        'requires_explicit_integration_and_source_recheck':True,'complete_company_action_feed':False,
        'ordinary_eligible_holder_cash_scope':'gross, before investor-specific dividend tax',
        'no_future_labels_or_position_outcomes_used':True})
    print('Two issuer-specific events normalized; not merged into execution package')

if __name__=='__main__':main()
