// Tests de la couche service sans écran ni téléphone : node --test tests/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { creerService, creerFileAvis, ErreurApi } from '../src/service.js';

const reponse = (status, corps) => ({ ok: status < 400, status, json: async () => corps });
const memoire = () => { const m = new Map(); return { getItem: async (k) => m.get(k) ?? null, setItem: async (k, v) => m.set(k, v) }; };

test('envoie la clé et lit les alertes', async () => {
  let vu;
  const s = creerService({ baseUrl: 'http://x/', cle: 'K', fetchImpl: async (url, o) => { vu = { url, o }; return reponse(200, { alertes: [{ id: 'a' }] }); } });
  assert.deepEqual(await s.alertes(), [{ id: 'a' }]);
  assert.equal(vu.url, 'http://x/v1/alertes?limite=50');
  assert.equal(vu.o.headers['X-API-Key'], 'K');
});

test('401 devient CLE_INVALIDE', async () => {
  const s = creerService({ baseUrl: 'http://x', cle: 'mauvaise', fetchImpl: async () => reponse(401, {}) });
  await assert.rejects(s.modele(), (e) => e instanceof ErreurApi && e.code === 'CLE_INVALIDE');
});

test('réseau coupé devient HORS_LIGNE', async () => {
  const s = creerService({ baseUrl: 'http://x', cle: 'K', fetchImpl: async () => { throw new TypeError('Network request failed'); } });
  await assert.rejects(s.alertes(), (e) => e.code === 'HORS_LIGNE');
});

test('délai dépassé devient DELAI', async () => {
  const lent = (url, o) => new Promise((_, rej) => o.signal.addEventListener('abort', () => { const e = new Error('abort'); e.name = 'AbortError'; rej(e); }));
  const s = creerService({ baseUrl: 'http://x', cle: 'K', fetchImpl: lent, delaiMs: 50 });
  await assert.rejects(s.alertes(), (e) => e.code === 'DELAI');
});

test('avis gardés hors ligne puis envoyés au retour du réseau', async () => {
  const file = creerFileAvis(memoire());
  await file.ajouter({ id: 'a1', verdict: 'fraude_confirmee', analyste: 'AB' });
  await file.ajouter({ id: 'a2', verdict: 'legitime', analyste: 'AB' });
  let reseau = false;
  const envoyes = [];
  const s = { envoyerAvis: async (id) => { if (!reseau) throw new ErreurApi('HORS_LIGNE', ''); envoyes.push(id); } };
  assert.deepEqual(await file.vider(s), { envoyes: 0, restants: 2 });
  reseau = true;
  assert.deepEqual(await file.vider(s), { envoyes: 2, restants: 0 });
  assert.deepEqual(envoyes, ['a1', 'a2']);
});
