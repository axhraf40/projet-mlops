// Couche service : tous les appels à l'API passent ici. Aucun composant React ne parle à fetch.
// Chaque échec technique devient une erreur typée que l'écran sait afficher.

export class ErreurApi extends Error {
  constructor(code, message) {
    super(message);
    this.code = code; // HORS_LIGNE | DELAI | CLE_INVALIDE | ENTREE_INVALIDE | SERVEUR
  }
}

export function creerService({ baseUrl, cle, fetchImpl = globalThis.fetch, delaiMs = 4000 }) {
  async function appel(chemin, options = {}) {
    const ctrl = new AbortController();
    const minuterie = setTimeout(() => ctrl.abort(), delaiMs);
    let r;
    try {
      r = await fetchImpl(baseUrl.replace(/\/$/, '') + chemin, {
        ...options,
        signal: ctrl.signal,
        headers: { 'Content-Type': 'application/json', 'X-API-Key': cle, ...(options.headers || {}) },
      });
    } catch (e) {
      if (e.name === 'AbortError') throw new ErreurApi('DELAI', `Le service n'a pas répondu en ${delaiMs / 1000} s.`);
      throw new ErreurApi('HORS_LIGNE', 'Service injoignable : vérifiez le réseau ou l’adresse de l’API.');
    } finally {
      clearTimeout(minuterie);
    }
    if (r.status === 401) throw new ErreurApi('CLE_INVALIDE', 'Clé d’API refusée : vérifiez les réglages.');
    if (r.status === 422) throw new ErreurApi('ENTREE_INVALIDE', 'Donnée refusée par le service.');
    if (!r.ok) throw new ErreurApi('SERVEUR', `Erreur du service (${r.status}).`);
    return r.json();
  }

  return {
    modele: () => appel('/v1/modele'),
    alertes: () => appel('/v1/alertes?limite=50').then((d) => d.alertes),
    envoyerAvis: (id, verdict, analyste) =>
      appel(`/v1/alertes/${encodeURIComponent(id)}/avis`, {
        method: 'POST',
        body: JSON.stringify({ verdict, analyste }),
      }),
  };
}

// File d'avis hors ligne : un avis donné sans réseau est gardé puis envoyé au retour du réseau.
export function creerFileAvis(stockage, cleStockage = 'avis_en_attente') {
  async function lire() {
    const brut = await stockage.getItem(cleStockage);
    return brut ? JSON.parse(brut) : [];
  }
  return {
    lire,
    async ajouter(avis) {
      const file = await lire();
      file.push({ ...avis, horodatage: new Date().toISOString() });
      await stockage.setItem(cleStockage, JSON.stringify(file));
      return file.length;
    },
    // Envoie dans l'ordre ; s'arrête au premier échec réseau et garde le reste.
    async vider(service) {
      const file = await lire();
      let envoyes = 0;
      for (const a of file) {
        try {
          await service.envoyerAvis(a.id, a.verdict, a.analyste);
          envoyes += 1;
        } catch (e) {
          if (e.code === 'HORS_LIGNE' || e.code === 'DELAI') break;
          envoyes += 1; // erreur définitive (clé, donnée) : on ne bloque pas la file
        }
      }
      await stockage.setItem(cleStockage, JSON.stringify(file.slice(envoyes)));
      return { envoyes, restants: file.length - envoyes };
    },
  };
}
