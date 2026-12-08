// Application des analystes fraude : file de revue, décision en un geste, fonctionnement hors ligne.
// Quatre états d'écran : chargement, liste, vide, erreur ; plus un bandeau « hors ligne » qui
// affiche la dernière file connue et garde les avis jusqu'au retour du réseau.
import { useCallback, useEffect, useMemo, useState } from 'react';
import { ActivityIndicator, FlatList, Pressable, RefreshControl, SafeAreaView, StyleSheet, Text, TextInput, View } from 'react-native';
import { StatusBar } from 'expo-status-bar';
import AsyncStorage from '@react-native-async-storage/async-storage';
import NetInfo from '@react-native-community/netinfo';
import Constants from 'expo-constants';
import { creerFileAvis, creerService } from './src/service';

const DEFAUT = Constants.expoConfig?.extra ?? {};
const C = { bleu: '#1F3A5F', vert: '#0B6B2E', rouge: '#990033', gris: '#5B6770', fond: '#F5F7FA' };

export default function App() {
  const [reglages, setReglages] = useState({ url: DEFAUT.apiUrl ?? 'http://192.168.1.10:8000', cle: '', analyste: 'mobile' });
  const [voirReglages, setVoirReglages] = useState(false);
  const [etat, setEtat] = useState('chargement'); // chargement | liste | vide | erreur
  const [erreur, setErreur] = useState('');
  const [alertes, setAlertes] = useState([]);
  const [modele, setModele] = useState(null);
  const [enLigne, setEnLigne] = useState(true);
  const [majLe, setMajLe] = useState(null);
  const [enAttente, setEnAttente] = useState(0);
  const [message, setMessage] = useState('');

  const service = useMemo(() => creerService({ baseUrl: reglages.url, cle: reglages.cle }), [reglages]);
  const fileAvis = useMemo(() => creerFileAvis(AsyncStorage), []);

  useEffect(() => {
    AsyncStorage.getItem('reglages').then((r) => {
      if (r) setReglages(JSON.parse(r)); else setVoirReglages(true);
    });
    return NetInfo.addEventListener((s) => setEnLigne(Boolean(s.isConnected && s.isInternetReachable !== false)));
  }, []);

  const charger = useCallback(async () => {
    if (!reglages.cle) { setEtat('erreur'); setErreur('Renseignez la clé d’API dans les réglages.'); return; }
    try {
      const envoi = await fileAvis.vider(service);
      setEnAttente(envoi.restants);
      if (envoi.envoyes) setMessage(`${envoi.envoyes} avis envoyé(s) au retour du réseau.`);
      const [m, a] = await Promise.all([service.modele(), service.alertes()]);
      setModele(m); setAlertes(a); setMajLe(new Date());
      await AsyncStorage.setItem('derniere_file', JSON.stringify({ a, m, t: Date.now() }));
      setEtat(a.length ? 'liste' : 'vide');
    } catch (e) {
      const cache = JSON.parse((await AsyncStorage.getItem('derniere_file')) || 'null');
      if ((e.code === 'HORS_LIGNE' || e.code === 'DELAI') && cache) {
        setEnLigne(false); setAlertes(cache.a); setModele(cache.m); setMajLe(new Date(cache.t));
        setEtat(cache.a.length ? 'liste' : 'vide');
      } else { setErreur(e.message); setEtat('erreur'); }
    }
  }, [service, fileAvis, reglages.cle]);

  useEffect(() => { if (!voirReglages) charger(); }, [charger, voirReglages, enLigne]);

  async function decider(alerte, verdict) {
    setAlertes((l) => l.filter((x) => x.id !== alerte.id));
    try {
      await service.envoyerAvis(alerte.id, verdict, reglages.analyste);
      setMessage(verdict === 'fraude_confirmee' ? 'Fraude confirmée : opposition à lancer.' : 'Paiement libéré.');
    } catch (e) {
      const n = await fileAvis.ajouter({ id: alerte.id, verdict, analyste: reglages.analyste });
      setEnAttente(n);
      setMessage(`Hors ligne : avis gardé sur le téléphone (${n} en attente).`);
    }
  }

  async function enregistrer() {
    await AsyncStorage.setItem('reglages', JSON.stringify(reglages));
    setVoirReglages(false); setEtat('chargement');
  }

  if (voirReglages) {
    return (
      <SafeAreaView style={s.page}>
        <Text style={s.titre}>Réglages</Text>
        <Text style={s.label}>Adresse de l’API (IP du PC sur le Wi-Fi)</Text>
        <TextInput style={s.champ} value={reglages.url} onChangeText={(url) => setReglages({ ...reglages, url })} autoCapitalize="none" />
        <Text style={s.label}>Clé d’API</Text>
        <TextInput style={s.champ} value={reglages.cle} onChangeText={(cle) => setReglages({ ...reglages, cle })} secureTextEntry autoCapitalize="none" />
        <Text style={s.label}>Nom de l’analyste</Text>
        <TextInput style={s.champ} value={reglages.analyste} onChangeText={(analyste) => setReglages({ ...reglages, analyste })} />
        <Pressable style={[s.bouton, { backgroundColor: C.bleu }]} onPress={enregistrer}><Text style={s.btnTxt}>Enregistrer</Text></Pressable>
      </SafeAreaView>
    );
  }

  return (
    <SafeAreaView style={s.page}>
      <StatusBar style="light" />
      <View style={s.entete}>
        <Text style={s.enteteTxt}>File de revue fraude</Text>
        <Pressable onPress={() => setVoirReglages(true)}><Text style={s.lien}>Réglages</Text></Pressable>
      </View>
      {!enLigne && (
        <Text style={[s.bandeau, s.horsLigne]}>
          Hors ligne. File affichée : {majLe ? majLe.toLocaleTimeString() : 'inconnue'}. Vos avis sont gardés et partiront au retour du réseau.
        </Text>
      )}
      {enAttente > 0 && enLigne && <Text style={[s.bandeau, s.info]}>{enAttente} avis en attente d’envoi.</Text>}
      {!!message && <Text style={[s.bandeau, s.info]} onPress={() => setMessage('')}>{message}</Text>}

      {etat === 'chargement' && <ActivityIndicator style={{ marginTop: 40 }} size="large" color={C.bleu} />}
      {etat === 'erreur' && (
        <View style={s.centre}>
          <Text style={[s.bandeau, s.horsLigne]}>{erreur}</Text>
          <Pressable style={[s.bouton, { backgroundColor: C.bleu }]} onPress={() => { setEtat('chargement'); charger(); }}><Text style={s.btnTxt}>Réessayer</Text></Pressable>
        </View>
      )}
      {etat === 'vide' && <Text style={s.centreTxt}>Aucune alerte en attente.</Text>}
      {etat === 'liste' && (
        <FlatList
          data={alertes}
          keyExtractor={(a) => a.id}
          refreshControl={<RefreshControl refreshing={false} onRefresh={charger} />}
          renderItem={({ item }) => (
            <View style={s.carte}>
              <Text style={s.score}>{(item.score * 100).toFixed(1)} %  ·  {item.Amount.toFixed(2)} €</Text>
              <Text style={s.motifs}>Motifs : {item.motifs.join(', ')}  ·  {item.ts.slice(11, 19)}</Text>
              <View style={s.ligne}>
                <Pressable style={[s.bouton, { backgroundColor: C.rouge }]} onPress={() => decider(item, 'fraude_confirmee')}><Text style={s.btnTxt}>Fraude</Text></Pressable>
                <Pressable style={[s.bouton, { backgroundColor: C.vert }]} onPress={() => decider(item, 'legitime')}><Text style={s.btnTxt}>Légitime</Text></Pressable>
              </View>
            </View>
          )}
        />
      )}
      <Text style={s.pied}>
        {modele ? `Modèle ${modele.nom} v${modele.version} · seuil ${(modele.seuil_alerte * 100).toFixed(1)} %` : 'Modèle inconnu'} · décision finale par l’analyste
      </Text>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  page: { flex: 1, backgroundColor: C.fond },
  entete: { backgroundColor: C.bleu, padding: 16, paddingTop: 40, flexDirection: 'row', justifyContent: 'space-between', borderLeftWidth: 8, borderLeftColor: '#00B050' },
  enteteTxt: { color: '#fff', fontSize: 18, fontWeight: '700' },
  lien: { color: '#DCE6F2' },
  titre: { fontSize: 22, fontWeight: '700', color: C.bleu, margin: 16, marginTop: 48 },
  label: { marginHorizontal: 16, marginTop: 12, color: C.gris },
  champ: { backgroundColor: '#fff', marginHorizontal: 16, marginTop: 4, padding: 10, borderRadius: 6, borderWidth: 1, borderColor: '#D5DCE4' },
  bandeau: { margin: 12, padding: 10, borderRadius: 6 },
  horsLigne: { backgroundColor: '#FBE9EE', color: C.rouge },
  info: { backgroundColor: '#E6F6EC', color: C.vert },
  centre: { alignItems: 'center', marginTop: 30 },
  centreTxt: { textAlign: 'center', marginTop: 40, color: C.gris },
  carte: { backgroundColor: '#fff', marginHorizontal: 12, marginVertical: 6, padding: 14, borderRadius: 8 },
  score: { fontSize: 18, fontWeight: '700', color: '#1d2733' },
  motifs: { color: C.gris, marginTop: 4 },
  ligne: { flexDirection: 'row', gap: 10, marginTop: 10 },
  bouton: { paddingVertical: 10, paddingHorizontal: 18, borderRadius: 6, margin: 4, alignSelf: 'flex-start' },
  btnTxt: { color: '#fff', fontWeight: '600' },
  pied: { textAlign: 'center', color: C.gris, fontSize: 12, padding: 10 },
});
