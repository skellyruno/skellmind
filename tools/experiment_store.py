"""Durable local experiment journal; trusted reports, explicit activation, no private upload."""
import json
import sqlite3
from evolution import fingerprint


class ExperimentStore:
    def __init__(self, path, baseline):
        self.db = sqlite3.connect(path, timeout=5, isolation_level=None)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.execute('PRAGMA busy_timeout=5000')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS reports (digest TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, config TEXT NOT NULL, report TEXT REFERENCES reports(digest));
        CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, action TEXT NOT NULL, config TEXT NOT NULL, report TEXT REFERENCES reports(digest));
        CREATE TABLE IF NOT EXISTS knowledge (id TEXT PRIMARY KEY, text TEXT NOT NULL, source TEXT NOT NULL);''')
        with self.transaction():
            self.db.execute('INSERT INTO history(config) SELECT ? WHERE NOT EXISTS(SELECT 1 FROM history)', (self.encode(baseline),))

    @staticmethod
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

    def transaction(self):
        from contextlib import contextmanager
        @contextmanager
        def run():
            self.db.execute('BEGIN IMMEDIATE')
            try:
                yield
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK')
                raise
        return run()

    @property
    def active(self):
        return json.loads(self.db.execute('SELECT config FROM history ORDER BY id DESC LIMIT 1').fetchone()[0])

    def save(self, report):
        data = dict(report)
        digest = data.pop('report_sha256', None)
        if digest != fingerprint(data) or data.get('version') != 1 or data.get('promoted') is not False:
            raise ValueError('invalid experiment report')
        payload = self.encode(report)
        if len(payload.encode()) > 1048576:
            raise ValueError('report size')
        with self.transaction():
            if self.db.execute('SELECT COUNT(*) FROM reports').fetchone()[0] >= 4096 and not self.db.execute('SELECT 1 FROM reports WHERE digest=?',(digest,)).fetchone():
                raise ValueError('report capacity')
            self.db.execute('INSERT OR IGNORE INTO reports VALUES (?,?)', (digest, payload))
        return digest

    def activate(self, digest, *, approved=False):
        if approved is not True:
            raise ValueError('explicit approval required')
        with self.transaction():
            row = self.db.execute('SELECT payload FROM reports WHERE digest=?', (digest,)).fetchone()
            if row is None:
                raise ValueError('unknown report')
            report = json.loads(row[0]); raw = dict(report); raw.pop('report_sha256')
            if fingerprint(raw) != digest or report['baseline'] != self.active or report['eligible_for_review'] is not True:
                raise ValueError('invalid or stale report')
            test = report['holdout']
            if test['regressions'] or not 0 <= test['baseline_correct'] < test['candidate_correct'] <= test['cases']:
                raise ValueError('holdout gate')
            if self.db.execute('SELECT COUNT(*) FROM history').fetchone()[0] >= 64:
                raise ValueError('activation capacity')
            self.db.execute('INSERT INTO history(config,report) VALUES (?,?)', (self.encode(report['selected']), digest))
            self.db.execute('INSERT INTO events(action,config,report) VALUES (?,?,?)', ('activate',self.encode(report['selected']),digest))
        return self.active

    def rollback(self):
        with self.transaction():
            if self.db.execute('SELECT COUNT(*) FROM history').fetchone()[0] < 2:
                raise ValueError('no previous configuration')
            self.db.execute('DELETE FROM history WHERE id=(SELECT MAX(id) FROM history)')
            self.db.execute('INSERT INTO events(action,config) VALUES (?,?)', ('rollback',self.encode(self.active)))
        return self.active

    def remember(self, key, text, source):
        if any(not isinstance(v,str) or not 1 <= len(v.encode('utf-8')) <= bound for v,bound in ((key,64),(text,4096),(source,256))):
            raise ValueError('knowledge bounds')
        with self.transaction():
            old=self.db.execute('SELECT text,source FROM knowledge WHERE id=?',(key,)).fetchone()
            if old:
                if old != (text,source):raise ValueError('immutable knowledge id')
                return
            if self.db.execute('SELECT COUNT(*) FROM knowledge').fetchone()[0]>=256:raise ValueError('knowledge capacity')
            self.db.execute('INSERT INTO knowledge VALUES (?,?,?)',(key,text,source))

    def records(self):
        return {k:{'text':t,'source':s} for k,t,s in self.db.execute('SELECT id,text,source FROM knowledge ORDER BY id')}

    def events(self):
        return [(a,json.loads(c),r) for a,c,r in self.db.execute('SELECT action,config,report FROM events ORDER BY id')]

    def close(self):
        self.db.close()
