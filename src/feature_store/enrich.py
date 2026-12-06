"""Обогащение модели характеристиками двигателя NASA.
"""
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from io import BytesIO
from urllib.robotparser import RobotFileParser

import redis
import requests
from pypdf import PdfReader
from sqlalchemy import create_engine, text

SOURCE_PAGE = 'https://ntrs.nasa.gov/citations/20120003211'
PDF_URL = 'https://ntrs.nasa.gov/api/citations/20120003211/downloads/20120003211.pdf?attachment=true'
DOC_ID = 'NASA/TM-2012-217432'  # сверить с карточкой документа
MODEL_NAME = 'CMAPSS'
USER_AGENT = os.getenv('ENRICH_USER_AGENT', 'CMAPSS-Student-Project/1.0 (contact: https://github.com/DevDaveNull/iu_finalproj)')
PAUSE_S = 3
DATABASE_URL = os.getenv('DATABASE_URL', 'postgresql+psycopg2://pm_user:pm_pass@localhost:5432/pm_db')
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')

# Фразы должны совпадать с текстом PDF иначсе не извлечь
# (a 90,000-lb thrust class turbofan engine, bypass ratio of approximately 8.4 и т.д)
THRUST = re.compile(r'([\d,]+)-lb\s+thrust\s+class', re.I)
BYPASS = re.compile(r'bypass\s+ratio\s+of\s+(?:approximately\s+)?(\d+(?:\.\d+)?)', re.I)
SPOOL = re.compile(r'(single|two|three|dual)[- ]spool', re.I)
SPOOL_N = {'single': 1, 'two': 2, 'dual': 2, 'three': 3}


def allowed(url):
    rp = RobotFileParser()
    rp.set_url(f'https://{requests.utils.urlparse(url).netloc}/robots.txt')
    rp.read()
    return rp.can_fetch(USER_AGENT, url)


def get(url):
    if not allowed(url):
        raise PermissionError(f'robots.txt запрещает: {url}')
    time.sleep(PAUSE_S)
    r = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=60)
    r.raise_for_status()
    return r


def scrape():
    page = get(SOURCE_PAGE)
    if DOC_ID not in page.text:
        raise ValueError(f'на странице нет {DOC_ID}')

    pdf = get(PDF_URL).content
    text_ = ' '.join(p.extract_text() or '' for p in PdfReader(BytesIO(pdf)).pages)

    t, b, s = THRUST.search(text_), BYPASS.search(text_), SPOOL.search(text_)
    if not (t and b and s):
        raise ValueError('не все атрибуты найдены в PDF, проверьте регулярные выражения')

    data = {
        'thrust_lbf': int(t.group(1).replace(',', '')),
        'bypass_ratio': float(b.group(1)),
        'spool_count': SPOOL_N[s.group(1).lower()],
        'document_id': DOC_ID,
        'source_url': PDF_URL,
        'pdf_sha256': hashlib.sha256(pdf).hexdigest(),
        'fetched_at': datetime.now(timezone.utc),
    }
    if not (50_000 <= data['thrust_lbf'] <= 150_000 and 1.0 <= data['bypass_ratio'] <= 15.0):
        raise ValueError(f'значения вне допустимых диапазонов: {data}')
    return data


def save(data):
    engine = create_engine(DATABASE_URL)
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO feature_store.engine_type_attributes
                (model, thrust_lbf, bypass_ratio, spool_count, document_id,
                 source_url, pdf_sha256, fetched_at)
            VALUES (:m, :th, :bpr, :sp, :doc, :src, :sha, :ts)
            ON CONFLICT (model) DO UPDATE SET
                thrust_lbf = EXCLUDED.thrust_lbf, bypass_ratio = EXCLUDED.bypass_ratio,
                spool_count = EXCLUDED.spool_count, document_id = EXCLUDED.document_id,
                source_url = EXCLUDED.source_url, pdf_sha256 = EXCLUDED.pdf_sha256,
                fetched_at = EXCLUDED.fetched_at
        """), {'m': MODEL_NAME, 'th': data['thrust_lbf'], 'bpr': data['bypass_ratio'],
               'sp': data['spool_count'], 'doc': data['document_id'],
               'src': data['source_url'], 'sha': data['pdf_sha256'], 'ts': data['fetched_at']})
    engine.dispose()

    payload = {**data, 'fetched_at': data['fetched_at'].isoformat()}
    redis.Redis.from_url(REDIS_URL, decode_responses=True).set(
        f'engine_type:{MODEL_NAME}', json.dumps(payload))


def main():
    data = scrape()
    save(data)
    print(json.dumps({**data, 'fetched_at': data['fetched_at'].isoformat()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()