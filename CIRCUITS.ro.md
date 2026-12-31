# Cum poate vsaLLM să construiască o funcție și apoi să o folosească drept primitivă

[English](CIRCUITS.md) · Propunere pentru review · 31 decembrie 2026 · Fără schimbări de model sau de execuție

**Propun să păstrăm un singur vsaLLM.** Îl învățăm să răspundă repetat la aceeași întrebare, la orice nivel al planului. „Ce circuit poate produce rezultatul de care am nevoie aici și de unde îi iau argumentele?”

O funcție este un circuit SOP Lang cu intrări declarate și un rezultat. După ce e definită, poate fi folosită printr-o singură referință, la fel ca o operație elementară. Modelul poate alege o funcție creată cu două replici înainte, chiar dacă numele ei n-a apărut în antrenare. **Acesta este lucrul pe care trebuie să-l demonstrăm.**

## 1. Un singur exemplu, de la cerere până la răspuns

> Pentru mine, un client valoros are cel puțin trei comenzi și a cheltuit peste 1.000 €. Câți clienți valoroși am în România?

Presupunem că următoarele date sunt deja disponibile în sesiune. Dacă lipsesc, modelul trebuie să le ceară sau să spună ce poate stabili.

| Client | Țara | Comenzi | Cheltuieli |
|---|---|---:|---:|
| Ana | România | 3 | 1.200 € |
| Dan | România | 4 | 1.000 € |
| Irina | Franța | 4 | 2.200 € |
| Paul | România | 2 | 2.500 € |
| Vera | România | 5 | 2.400 € |

### De sus în jos, planificăm ce rezultat trebuie produs

1. Modelul alege să numere clienții care îndeplinesc o condiție. A găsit în `knowledgeBase` un circuit general care primește o colecție și o funcție de verificare. Știe să numere orice fel de obiecte.
2. Leagă prima intrare de clienții din sesiune. A doua cere o funcție care primește un client și spune dacă se califică. Aici avem prima problemă mai mică.
3. Modelul alege să combine două condiții. Clientul trebuie să fie din România și să fie valoros. Prima se poate construi din comparația a două valori. Pentru a doua, modelul folosește definiția dată de interlocutor.
4. Definește un circuit reutilizabil pentru „valoros”. Identifică separat numărul minim de comenzi, pragul de cheltuieli și cele două comparații. Egalitatea se acceptă numai la numărul de comenzi.

Planul poate rămâne incomplet cât timp modelul se ocupă de una dintre intrări. Un subplan poate fi folosit în mai multe locuri. De aceea, structura generală este un graf.

### De jos în sus, compunem și executăm

Mai jos este o reprezentare pentru cititor a circuitelor propuse. Numele sunt alese pentru explicație. Modelul ar indica fire SOP Lang prin referințe.

```text
valoros(client, minimComenzi, prag) =
    client.comenzi >= minimComenzi ȘI client.cheltuieli > prag

eligibil(client, țară, minimComenzi, prag) =
    client.țară = țară ȘI valoros(client, minimComenzi, prag)

raport(clienți, țară, minimComenzi, prag) =
    numărăDacă(clienți, client ↦ eligibil(client, țară, minimComenzi, prag))
```

Executorul verifică mai întâi dacă definițiile se potrivesc. Apoi pornește de la `raport` și cere valorile de care are nevoie. Condiția se aplică fiecărui client. Rezultatele urcă spre apelant. O ramură condițională nefolosită nu se execută.

Răspunsul este **doi clienți, Ana și Vera**. vsaLLM a ales regula o dată. Executorul o aplică de cinci ori. Dacă lista are un milion de rânduri, definiția rămâne aceeași. Costul execuției crește cu datele, iar limitele practice trebuie raportate.

### Testul cel mai interesant este conversația de după

Fiecare continuare de mai jos pornește de la primul răspuns.

| Ce spune omul | Ce păstrăm și ce schimbăm | Rezultat |
|---|---|---|
| „Și dacă pragul ar fi 2.000 €?” | Același circuit, schimbăm doar argumentul `prag` pentru o rulare. | Vera. Definiția inițială rămâne disponibilă. |
| „Dar cu minimum două comenzi?” | Schimbăm celălalt parametru numeric. | Ana, Paul și Vera. |
| „Cât au cheltuit împreună?” | Refolosim selecția și înlocuim numărarea cu însumarea cheltuielilor. | 3.600 €. |
| „De ce l-ai exclus pe Dan?” | Consultăm comparația și valorile din prima execuție. | A cheltuit exact 1.000 €. Regula cere peste 1.000 €. |
| „De acum include și pragul exact.” | Modelul propune o versiune nouă cu `≥` la cheltuieli și alege explicit salvarea în sesiune. | În noua versiune intră și Dan. Prima explicație rămâne verificabilă. |
| „Am plătit 12 € pe taxi. Câți clienți valoroși aveam în România?” | Informația despre taxi nu are legătură cu pragul. | Tot doi. |

Aceeași abordare deservește discuția cu Max. „Dar al tău?” păstrează proprietatea „nume” și schimbă persoana. „Pot să îți spun Robo?” cere tratarea unei propuneri. O citire simplă poate folosi direct unealta de sesiune. Nu obligăm modelul să scrie un program pentru orice replică.

## 2. Cum ajunge un circuit nou să fie o primitivă

**Pentru model, primitivă înseamnă că îl poate alege ca întreg. Pentru executor, circuitul rămâne inspectabil.** Păstrăm trei lucruri distincte.

| Obiect | Ce conține | Ce se poate schimba |
|---|---|---|
| Definiția | Parametri identificați individual, tipuri, unități, rezultat, corp, dependențe și sursa regulii | O schimbare de logică produce o versiune nouă. |
| Apelul | Referința la versiune și legătura explicită a fiecărui parametru cu un argument | Alt prag produce alt apel, fără să rescrie definiția. |
| Execuția | Apelul, versiunea datelor, rezultatul și dovezile sau eroarea | O rulare nouă primește o identitate proprie. Putem explica rezultatul vechi. |

Rețeaua învață **să aleagă între circuitele pe care le vede**. Meniul de tooluri rămâne stabil. `Retrieval` aduce din `knowledgeBase` și `sessionState` descrieri scurte ale circuitelor relevante. `workingMemory` include și definițiile tocmai construite. O descriere spune ce face circuitul, ce intrări cere, ce condiții aplică și de unde provin. Corpul complet se deschide când trebuie construit, explicat sau corectat.

Tipurile singure sunt insuficiente. „Client valoros” și „client cu datorii” pot avea exact aceleași tipuri de intrare și ieșire. Modelul trebuie să vadă criteriul care le deosebește. În vsaLLM actual, o referință primește o adresă internă. Adresa singură nu transmite sensul funcției. Trebuie să legăm alegerea de conținutul descrierii și de firele sursă, inclusiv la antrenare.

Folosirea imediată a unei funcții create în sesiune și învățarea neuronală sunt două lucruri diferite. Prima cere o referință disponibilă. A doua cere antrenare pe multe situații în care funcția potrivită diferă. O definiție privată nu se publică automat în baza comună.

## 3. Ce decide modelul și ce face executorul

Propun o interfață cu patru acțiuni pentru construcție și execuție. Acestea sunt semnificațiile acțiunilor, încă nu o schemă definitivă.

| Acțiune | Ce alege vsaLLM | Ce întoarce executorul |
|---|---|---|
| `use` | Locul din plan și circuitul existent pe care îl va folosi acolo | Un apel cu intrările circuitului, fiecare cu identitate proprie. |
| `define` | Locul unde e nevoie de o funcție nouă, parametrii ei și rezultatul cerut | O definiție locală în lucru. Modelul îi construiește corpul tot prin aceste acțiuni. |
| `bind` | Intrarea exactă și sursa valorii, care poate fi un parametru, o dată, un rezultat sau chiar o funcție | Legătura verificată sau motivul precis al respingerii. |
| `run` | Apelul complet pe care dorește să îl evalueze | Rezultat verificabil, informație lipsă sau eroare localizată. |

O intrare care așteaptă o funcție poate primi `valoros`. O intrare care așteaptă o valoare poate primi rezultatul unui apel al acelei funcții. Parametrul declarat `prag` este intenționat variabil. O valoare absentă din date este necunoscută. O intrare încă necompletată reprezintă lucru rămas. Cele trei situații trebuie să ajungă distinct la model.

**Concret, pentru a număra**, modelul alege `use(numărăDacă)`, leagă lista, deschide `define` pentru condiția care lipsește, apoi folosește aceleași operații în interior. Când definiția este completă și validă, modelul o poate alege ca întreg. Un apel complet rămâne disponibil până când modelul cere execuția. Pentru o corecție, modelul indică legătura sau subcircuitul înlocuit. Se creează o versiune nouă și se refac numai rezultatele dependente.

Funcția care verifică un client primește clientul de la `numărăDacă`. Țara, pragul și numărul minim de comenzi provin din apelul exterior al funcției `raport`. Aceste legături rămân explicite când trecem la nivelul următor. Dacă modelul alege să refolosească `valoros` într-un alt raport, el decide de unde vin noile argumente.

Nu vrem să reintroducem editorul de cod sub alte nume. La un circuit cunoscut, modelul trebuie să poată alege circuitul și argumentele împreună. Putem reprezenta aceasta ca o decizie cu mai multe legături explicite. Alegerea unui circuit cu zece parametri poate cere mai multe predicții. Vom număra toate predicțiile și toate trecerile prin rețea.

## 4. Cine coordonează nivelurile

**Același vsaLLM poate lua decizia la fiecare nivel.** Când deschide un subplan, păstrăm în `workingMemory` cererea inițială, partea relevantă, ce așteaptă apelantul, intrările disponibile, alternativele găsite și ce lipsește. La întoarcere, apelantul primește definiția, rezultatul sau problema întâlnită. Executorul ține evidența dependențelor. Modelul decide ce construiește, în ce ordine, dacă repară, cere lămuriri sau se oprește.

- **Planificare de sus în jos.** Plecăm de la rezultatul cerut. Fiecare intrare neacoperită poate deveni o problemă mai mică.
- **Construcție de jos în sus.** „Pentru mine, un client valoros este…” poate introduce o definiție înainte să existe vreo întrebare despre ea. O altă cerere o poate folosi mai târziu.
- **Alternare.** Când un subplan arată că lipsesc date sau că alegerea inițială era nepotrivită, modelul poate reveni la părinte, propune altă construcție sau cere informația lipsă.

`Reading` păstrează sintaxa din soplang-nlu. `Retrieval` caută definiții și dovezi. `Deduction` verifică relații și condiții, păstrând diferența dintre fals și necunoscut. `Decision` alege planul. `Execution` rulează circuitele. `Update` păstrează istoricul și aplică scrierile autorizate. Datele confirmate și definițiile locale salvate stau în `sessionState`. `history` păstrează legătura cu execuțiile anterioare.

Un circuit de calcul nu poate salva pe ascuns date despre utilizator, răspunde în locul modelului sau declanșa alte unelte cu efecte externe. Salvarea se face printr-un apel explicit, cu subiectul și valoarea indicate. Dacă lipsesc cheltuielile unui client eligibil după celelalte criterii, răspunsul arată ce se știe și ce rămâne incert.

## 5. Când ar merita alte modele

| Variantă | Ce problemă ar rezolva | Decizia propusă |
|---|---|---|
| Un vsaLLM folosit la toate nivelurile | Aceeași operație de a alege și lega circuite se repetă la fiecare nivel. | Prima opțiune. Schimbăm informația prezentată rețelei când intră într-un subplan. |
| Aceeași rețea, cu ieșiri specializate | Modelul alege bine circuitul, dar confundă argumentele sau nu știe când a terminat. | Separăm predicția circuitului, a argumentelor și a opririi, cu aceeași reprezentare învățată. |
| vsaLLM și un constructor specializat | Modelul înțelege bine cererea și scopurile, însă pierde sistematic construcția locală chiar cu toate informațiile disponibile. | De analizat numai după izolarea acestei pierderi. Constructorul ar primi un subscop explicit și ar propune un circuit verificabil. |
| Planificator și constructor noi | Ambele sarcini se încurcă reciproc în rețeaua comună, iar separarea aduce un câștig demonstrabil. | Deocamdată nu văd motiv să duplicăm rolul de planificare al vsaLLM. |

Orice politică suplimentară ar cere o decizie explicită privind regulile proiectului și o evaluare sub nume propriu. Executorul determinist nu necesită un model neuronal.

## 6. Cum vom ști că ideea este bună

**Proba decisivă.** După antrenare, interlocutorul introduce două reguli noi cu aceeași semnătură. Schimbăm numele, ordinea și poziția definițiilor. Cerem o a treia funcție care le combină, o aplicăm pe date noi, apoi modificăm o singură regulă și cerem explicația rezultatului anterior. Verificăm dacă modelul a ales funcțiile potrivite, dacă le-a refolosit și dacă a păstrat separat rezultatele vechi și noi.

Comparația corectă permite și variantei cu operații imediate să refolosească toată succesiunea anterioară schimbând un argument. Câștigul mai interesant ar fi ca modelul să ia o regulă definită pentru primul raport și să o folosească drept parte dintr-o soluție diferită. De exemplu, să compare între țări proporția de clienți valoroși, fără să reconstruiască definiția.

Pentru antrenare pornim de la circuite verificate și construim conversații care cer definirea, alegerea, compunerea și revizuirea lor. Ascundem pe rând o definiție, schimbăm un parametru, introducem alternative plauzibile sau dăm un rezultat anterior greșit. Urmărim decizia efectivă la fiecare nivel. Rezervăm familii întregi de circuite și conversații scrise independent pentru evaluare.

**Înainte de implementare**, reviewerii trebuie să poată descrie cu aceeași interfață o definiție nouă, două funcții de același tip, apeluri imbricate, o corecție locală și o întrebare de dialog fără calcul. Dacă pentru fiecare familie inventăm un tool nou sau modelul trebuie să refacă mereu corpul unei funcții cunoscute, propunerea nu și-a atins scopul.

[Planul general și controalele pentru evaluarea ulterioară](PLAN.md) · [Arhitectura cognitivă de astăzi](COGNITIVE-ARCHITECTURE.md)
