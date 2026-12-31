# vsaLLM și memoria procedurală

[English](CIRCUITS.md) · Propunere de arhitectură · 31 decembrie 2026 · Neimplementată în demo

## Cine folosește memoria de lucru

**`workingMemory` este selecția temporară de informații pentru următoarea predicție.** Nu este întreaga sesiune. Fiecare dintre cele trei modele are altă întrebare de rezolvat și, prin urmare, altă selecție. Datele comune se indică prin aceleași referințe.

| Model | De unde pornește selecția | Ce decide modelul |
|---|---|---|
| `deductionVSA` | Ce s-a schimbat, obiectele și faptele legate de schimbare, premisele și procedurile de deducție aplicabile | Ce implicații merită calculate prin `derive`, inclusiv când nu avem încă o întrebare |
| `vsaLLM` | Mesajul curent, discuția relevantă, scopurile rămase deschise, faptele și concluziile disponibile | Ce spune și ce cere omul, dacă e nevoie de `solve`, ce trebuie confirmat, memorat sau comunicat și când se oprește |
| `proceduralVSA` | Scopul primit prin `solve`, restricțiile lui, datele și metodele relevante, rezultatele parțiale | Ce proceduri de rezolvare aplică, ce argumente leagă și cum combină rezultatele |

**Cum alegem informațiile înainte să știm metoda?** Pornim de la ce avem deja, de exemplu schimbarea unei afirmații sau un scop explicit. Urmărim referințele către subiecți, relații, premise și surse. Aducem metode candidate după intrările sau rezultatele lor posibile. După o deducție, corecție ori cerere de informații refacem partea relevantă din selecție. O informație absentă din selecție poate exista în sesiune. Înregistrăm ce a fost disponibil fiecărui model și ce nu a încăput. Mecanismul de selecție trebuie verificat și la antrenare, și la rulare.

**Cum funcționează azi.** În WebMeet, când este activată pregătirea informațiilor, codul construiește o selecție comună pentru fragmentul de mesaj și starea curentă, înainte de alegerea uneltei. Adună observații din sesiune, istoric și baza de cunoștințe. În configurațiile compatibile, textVSA poate primi până la șase fire de rezumat, pe lângă desen și alte date de stare. Uneltele pot consulta informația mai bogată. În V6c, alături de mesaj și firele de stare, modelul vede rezumate și referințe selectabile. Faptele propuse sau spuse de interlocutor au prioritate. Dacă ocupă cel puțin opt locuri, lista de fapte selectabile poate să nu mai includă fapte externe, deși deducția le-a putut folosi. Opt nu este limita generală de context a modelului.

**Ce vede un circuit?** Primește argumentele alese și, când este necesar, acces doar pentru citire la o relație sau colecție identificată. Poate parcurge date mai mari decât intrarea modelului. Nu are nevoie de acces implicit la toată memoria de lucru. Deducțiile păstrate în sesiune își mențin premisele și statutul separat de afirmațiile confirmate. Recalculăm numai ce este afectat. O ipoteză nu devine realitate prin simpla repetare a unei concluzii.

**Ce învățăm din conversații?** Pentru `deductionVSA` putem folosi ca semnal de antrenare faptul că o concluzie corectă a contribuit ulterior la o rezolvare. Modelul primește numai ce era disponibil atunci. Faptul că o concluzie a rămas nefolosită într-o conversație nu dovedește că este inutilă. Pentru `proceduralVSA` știm deja scopul și urmărim contribuția la soluție. Cele două colecții din `proceduralMemory` pot folosi aceleași subcircuite învățate.

## Primul prototip și datele celor trei modele

[Planul de implementare și rezultatele verificării inițiale](PLAN.md) separă descoperirea procedurilor de folosirea lor într-o discuție. În [depozitul de date](https://github.com/ml-circuits-research/sop-llm-dataset/tree/main/datasets/common/simulation/batches/vsaLLM) păstrăm loturi separate pentru fiecare model. V6c rămâne doar pentru comparație. Nu îi preluăm ponderile, predicțiile, deciziile sau răspunsurile ca etichete.

**Cum obținem multe exemple cu cost mic.** O problemă rezolvată conține mai multe alegeri verificabile. Din program recuperăm operațiile, valorile care trec între ele și argumentele care pot varia. Dintr-o demonstrație recuperăm premisele comune și concluziile intermediare. Încercăm întâi procedurile învățate. Comparăm fragmentele rămase între probleme diferite, facem parametri din diferențele permise și desfacem fiecare apel ca să verificăm dacă reconstituie calculul. Apoi schimbăm datele, ordinea argumentelor și condițiile. Verificăm rezultatele independent când avem probe suplimentare. Variantele unei probleme rămân împreună. În Git păstrăm exemplele canonice comprimate. Refacem local combinațiile, candidații și istoricul de calcul.

**Ce poate dovedi prima probă.** Am regăsit calcule comune între programe de antrenare APPS și MBPP. O parte din asemănări țin de compilator. Această probă vede soluția. Următoarea cere alegerea procedurii și a argumentelor fără soluția de referință. Verificăm separat ce poate deduce primul model din fapte și ce poate calcula al doilea dintr-un scop. Urmează o probă cu text liber, în care modelul de conversație stabilește el însuși sensul cererii. Pentru comparația cu Qwen3 1.7B folosim aceleași 605 conversații din demo, inclusiv cazurile dificile.

**Când se schimbă o afirmație.** Înainte de decizia vsaLLM folosim conținutul nou doar provizoriu. O ipoteză sau un citat nu schimbă faptele. După ce vsaLLM autorizează o actualizare, verificăm din nou consecințele afectate. Păstrăm o concluzie cât timp are cel puțin o justificare completă, bazată pe premise încă valide. Un cerc de concluzii care se susțin numai între ele nu e o justificare.

**Când lipsește ceva.** Memoria de lucru indică dacă mai există referințe neafișate. Modelul poate cere extinderea selecției. Dacă o implicație nu a fost calculată încă, vsaLLM poate solicita o deducție orientată spre relația lipsă. În timpul unei rezolvări, proceduralVSA întoarce ce îi lipsește și unde poate relua calculul. Același rezultat obținut pe două căi păstrează justificările distincte, cu versiunile premiselor. La antrenare verificăm că două continuări diferite ale aceluiași dialog nu modifică intrările disponibile înaintea lor.

**Cine salvează o definiție.** Construirea sau revizuirea unei funcții poate fi chiar scopul delegat prin `solve`. proceduralVSA întoarce definiția ca rezultat. vsaLLM decide separat dacă o păstrează în sesiune și dacă o folosește acum.

## Prioritatea actuală

**Vrem ca sistemul să poată învăța metode noi și să le combine, fără să-i schimbăm codul pentru fiecare clasă de probleme.** Primul lucru pe care trebuie să-l construim este procesul complet prin care mai multe rezolvări dau naștere unei proceduri reutilizabile. Aceasta poate deveni apoi o parte din altă procedură învățată prin același proces.

**Putem preda sistemului o metodă pe care o cunoaștem deja.** Autorul datelor contează pentru proveniență. Mecanismul prin care se formează procedura stabilește ce a învățat sistemul.

- **Învățare din exemple pregătite de noi.** Folosim inclusiv codul nostru ca să producem probleme, valori intermediare, decizii și rezultate. Variem separat condițiile care schimbă metoda și detaliile care ar trebui să o lase neschimbată. Dacă sistemul deduce din aceste exemple o procedură parametrizată pe care o poate executa și combina singur, procedura este învățată.
- **Descoperire din programe.** Putem da ca date de antrenare și programe scrise de noi. Sistemul caută singur ce părți merită păstrate, ce rămâne comun și ce trebuie să devină argument. O metodă cunoscută și redescoperită astfel este la fel de utilă ca una nouă.
- **Ce excludem.** Nu introducem direct procedura dorită, nici tradusă mecanic în fire, nici ascunsă într-o operație de bază, într-o regulă de deducție, în datele oferite la rulare sau într-un apel către codul original. Traducerea unui program este permisă ca pregătire a datelor. Nu este suficientă pentru a-l admite în memoria comună.

**Cum păstrăm generalitatea.** La o familie nouă de probleme trebuie să putem adăuga exemple și să reluăm procesul de învățare cu aceleași mecanisme. Dacă pentru a reuși trebuie să introducem o regulă care recunoaște familia sau care îi furnizează rezolvarea, tocmai am identificat o lipsă în arhitectură. O consemnăm și lucrăm la reprezentarea sau operația generală care lipsește. Nu închidem cazul printr-o excepție.

**Prima dificultate tehnică este alegerea granițelor unei funcții.** O procedură prea specifică reproduce o singură rezolvare. Una prea generală lasă aproape toată munca în seama apelantului. Căutăm structura care păstrează relațiile esențiale, transformă diferențele utile în parametri și reduce munca necesară când o compunem cu alte metode. Verificăm și ce legături trebuie păstrate când aceeași informație este folosită în mai multe ramuri.

Un circuit SOP Lang poate reprezenta o funcție. Când îl folosim într-un plan mai mare, modelul îl poate alege ca întreg. O funcție nouă devine disponibilă printr-o referință în memorie. Rețeaua trebuie să învețe să aleagă după sens și condiții de aplicare, inclusiv când n-a mai întâlnit numele funcției.

## De unde apar primele proceduri

**Pornim cu `proceduralMemory` goală, înainte de învățarea din date.** Construim mai întâi mecanismul care descoperă proceduri, apoi îl folosim pentru a forma prima colecție. La folosire, vsaLLM găsește deja în memorie metodele învățate. Nu cerem modelului să le inventeze din nou la fiecare conversație.

| Ce proiectăm noi | Ce trebuie să rezulte din date |
|---|---|
| Limbajul SOP Lang și executorul general pentru valori, operații elementare, referințe, funcții, condiții și repetare | Ce operații formează împreună o metodă, ce se poate reutiliza, ce intrări și ce rezultate trebuie să aibă metoda |
| Un mecanism care compară soluții, extrage structuri comune și le verifică | Biblioteca de proceduri, inclusiv metode mai complexe construite din cele învățate anterior |
| O rețea care poate indica funcții prin referințe și poate lega argumente | Când merită folosită fiecare metodă, ce rezultate intermediare se combină și cum se adaptează la o cerere nouă |

**Comparația cu ce știm deja.** Putem compara comportamentul și structura circuitelor obținute cu algoritmii din codul nostru. Dacă le-am folosit și la pregătirea exemplelor, descriem rezultatul ca învățare ghidată. O soluție diferită poate fi la fel de corectă.

### Prima țintă este recuperarea capacităților vsaLLM de astăzi

Pornim de la sarcinile rezolvate de versiunea V6c. Vrem ca noua arhitectură să poată rezolva aceleași clase de cereri folosind proceduri învățate. Păstrăm separat erorile cunoscute ale implementării vechi. Răspunsurile pe care le produce pot conține greșeli.

**Cum pregătim datele pentru fiecare capacitate**

1. **Recuperăm situația.** Păstrăm cererea, istoricul real, starea sesiunii, sursele de cunoștințe și efectul cerut. Verificăm dacă exemplul vechi conține metoda sau doar afișarea unei concluzii deja calculate.
2. **Facem vizibilă rezolvarea.** În pregătirea datelor urmărim codul care a calculat concluzia, inclusiv calculele ascunse astăzi în unelte sau deducție. Păstrăm ce s-a citit, ce a depins de ce, condițiile deciziilor și rezultatele folosite ulterior. Separăm interpretarea cererii de algoritmul pur. Dacă metoda nu se poate recupera, exemplul poate verifica un rezultat, dar nu inventăm pași intermediari.
3. **Construim variații care disting deciziile.** Păstrăm relațiile și schimbăm domeniul, datele și formularea. Apoi păstrăm aproape aceeași formulare și schimbăm singura condiție care cere o altă metodă sau o altă legătură. Generăm și cazuri în care este suficientă citirea unui fapt ori lipsește o informație. Verificăm rezultatele printr-o implementare separată, prin relații care trebuie să rămână adevărate sau prin contraexemple. Notăm ce nu putem confirma.
4. **Învățăm procedurile și alegerea lor.** Din aceleași situații extragem metodele și pregătim separat deciziile celor trei modele. La fiecare pas înregistrăm ce vedea modelul, ce a ales și ce efect a produs.
5. **Refacem conversația.** Fiecare pas primește rezultatele produse până atunci de noul sistem. La o întrerupere, o corecție sau o alegere greșită folosim starea rezultată efectiv. Nu completăm din vechea implementare o concluzie pe care noul sistem nu a obținut-o.

**Cum poate `proceduralVSA` recunoaște o procedură fără nume dat de noi?** Derivăm o reprezentare din structura circuitului, legăturile dintre intrări și ieșiri, condițiile de aplicare și efectul observat când variem fiecare argument. Învățăm ce relații din cerere și din starea curentă corespund acestor proprietăți. Păstrăm separat proprietățile dovedite și regularitățile observate pe exemple. Metode diferite care pot continua corect același plan rămân alternative valide.

**Cum știm ce am recuperat?** Comparăm cu V6c pe aceleași clase de cereri și aceleași stări inițiale. Urmărim rezultatul cerut, ce s-a schimbat în sesiune și dacă răspunsul poate fi folosit corect la pasul următor. Menținem vizibile separat cazurile fără o procedură învățată, cele în care metoda nu a fost găsită și cele în care modelul a compus greșit metode disponibile. Reproducerea nivelului actual rămâne un obiectiv de demonstrat.

### Cum prelucrăm codul pe care îl avem

**Memoria pornește goală o singură dată.** La analiza fiecărui program încercăm mai întâi să reconstruim soluția cu procedurile învățate până atunci. Când reușim, obținem un exemplu nou de folosire a lor. Nu avem nevoie de o definiție nouă pentru fiecare rezolvare.

Codul scris de noi ne ajută și la **descoperirea granițelor**. Putem urmări ce informații citește o parte a programului, ce decizii depind de ele și care rezultate intermediare sunt folosite împreună. Variem separat datele și condițiile. Astfel putem observa ce rămâne stabil, ce trebuie parametrizat și unde două metode încetează să fie echivalente. Numele funcțiilor și împărțirea în fișiere din programul inițial sunt indicii pentru analiză, fără autoritate asupra viitoarei biblioteci.

Căutăm o metodă nouă în două locuri. În părțile care rămân neacoperite și în **combinațiile de metode cunoscute care reapar împreună**. A doua situație permite învățarea la un nivel superior chiar dacă putem deja executa fiecare pas. Păstrăm accesul la structura internă. Dacă gruparea veche ascunde o structură comună mai bună, putem redeschide acel circuit și compara alte împărțiri. Astfel ordinea în care întâlnim programele nu fixează definitiv biblioteca.

### Cum se formează o procedură

1. **Reprezentăm soluții întregi.** Din programe de antrenare obținem circuitele elementare și relațiile dintre rezultate. Păstrăm condițiile, ordinea și schimbările de stare care contează pentru rezultat. La prima trecere nu avem încă proceduri comune.
2. **Încercăm refolosirea, apoi descoperim ce se repetă.** Comparăm cu procedurile deja învățate. Căutăm structuri comune în soluții diferite, chiar dacă autorii le-au împărțit în funcții diferite. Învățăm unde merită trasată granița unei proceduri. Ceea ce diferă între utilizări poate deveni parametru, inclusiv o altă funcție.
3. **Verificăm prin înlocuire.** Refacem soluțiile folosind procedura propusă și verificăm că păstrează comportamentul relevant. Urmărim dacă aceeași structură poate fi folosită în alte combinații. Dacă doar am tradus o funcție existentă, consemnăm traducerea separat. Dacă avem numai intrări și răspunsuri, ele pot verifica ipoteze, dar nu ne spun singure ce algoritm le-a produs.
4. **Repetăm la nivelul următor.** O procedură verificată devine disponibilă ca unitate în alte circuite. Aplicăm din nou același mecanism asupra soluțiilor rescrise. Astfel pot apărea proceduri mai puternice fără să proiectăm noi câte o unealtă pentru fiecare familie de probleme.
5. **Învățăm folosirea lor.** Din aceleași soluții reconstruim ce informații avea modelul la fiecare alegere. Îl antrenăm să găsească metode, să compună apeluri, să refolosească rezultate și să construiască partea pentru care încă nu are o metodă.

**Sunt două forme de învățare.** Descoperirea structurii comune poate fi făcută prin analiza și compararea programelor. Rezultatul se păstrează explicit în `proceduralMemory`. Alegerea și compunerea în funcție de cerere se învață în ponderile rețelei. Ipoteza importantă este că metodele descoperite astfel sunt utile și pentru probleme organizate altfel decât cele din care le-am extras.

## Cum compunem o soluție din subprobleme

**Un plan compus se reprezintă printr-un graf de dependențe.** În `solve`, alegerea metodelor și legăturilor îi aparține modelului `proceduralVSA`. vsaLLM poate delega un scop fără să formuleze în prealabil subprobleme. În graf apar ce știm deja, ce mai trebuie aflat și apelurile care leagă aceste două părți. Graful poate fi incomplet. Nu trebuie să cunoaștem toată rezolvarea înainte de a începe.

Un **circuit** este o metodă reutilizabilă din `proceduralMemory`. Un **apel** aplică metoda într-o anumită situație. Un **fir** permite altui apel să indice exact ce rezultat folosește. Un fapt sau un fragment al cererii poate contribui la mai multe subprobleme. O subproblemă poate depinde de mai multe fragmente ale cererii, de starea sesiunii, de cunoștințe și de rezultate anterioare. Împărțirea textului în propoziții nu determină împărțirea problemei.

### Ce relații trebuie să putem reprezenta

| Situație | Mecanism general |
|---|---|
| Un rezultat este necesar mai departe | Legăm ieșirea unui apel la intrarea altuia. Putem construi legătura înainte să avem valoarea. |
| Mai multe calcule folosesc aceeași informație | Păstrăm o singură sursă la care pot trimite toate. Rezultatele rămân distincte. |
| Mai multe rezultate contribuie împreună | Un circuit primește fiecare rezultat în rolul potrivit. Când combinăm colecții, păstrăm identitatea obiectelor la care se referă fiecare fapt. |
| Mai multe metode rezolvă aceeași subproblemă | Sunt alternative. Modelul poate alege una, compara rezultatele sau reveni asupra alegerii. O metodă poate fi înlocuită dacă noul rezultat oferă ce a cerut apelantul. |
| Concluziile depind de ipoteze diferite sau se contrazic | Păstrăm sursele și ipotezele separat. Putem compara variantele fără a le trata ca simultan adevărate. |
| Aceeași operație trebuie aplicată repetat | Modelul alege o funcție și cum se aplică. Circuitul execută iterația, ramificarea sau recursia și transmite starea între pași. |
| Se schimbă o premisă ori apare o cerință nouă | Urmărim dependențele. Păstrăm rezultatele încă valabile și redeschidem ce a rămas fără justificare. |

Aceste relații se pot combina la orice nivel. Le reprezentăm prin referințe la rezultate și prin premisele de care depinde fiecare rezultat. Referința indică apelul, ieșirea, proprietatea folosită și versiunea. La reunire verificăm compatibilitatea premiselor. Două justificări independente ale aceleiași concluzii rămân separate, astfel încât pierderea uneia să nu o anuleze și pe cealaltă. Diferența esențială este între **am nevoie de toate aceste rezultate** și **am mai multe căi de a obține același rezultat**. Putem reprezenta ambele în același graf. În primul caz trebuie satisfăcute toate intrările necesare. În al doilea, o cale justificată poate fi suficientă.

### Cum descoperim ce se leagă de ce

**Dinspre scop spre date.** Modelul indică rezultatul de care are nevoie. Căutăm în `proceduralMemory` ce circuite îl pot produce. Intrările încă neacoperite ale unui apel ales devin subprobleme. Repetăm aceeași operație la fiecare nivel.

**Dinspre date spre scop.** Orice rezultat nou devine o sursă posibilă pentru mai multe intrări rămase deschise. Căutăm și ce alte circuite îl pot transforma în ceva util scopului. Nu executăm automat tot ce se potrivește. `Deduction` poate verifica o legătură sau semnala o incompatibilitate. `Retrieval` propune posibilități. Într-o rezolvare, `proceduralVSA` alege dacă și cum le folosește.

**Unde se întâlnesc.** Pentru fiecare intrare, modelul vede ce se cere acolo și ce oferă sursele disponibile. Trebuie să poată indica un fapt, un rezultat, o parte a unui rezultat sau chiar o funcție. Dacă nicio sursă nu ajunge, poate construi încă un subcircuit. Dacă alegerea nu mai poate fi justificată, poate revizui acea parte din plan. O lipsă a sistemului și o informație pe care doar interlocutorul o poate furniza cer reacții diferite.

**Cum alegem o combinație coerentă.** Legăturile pot depinde una de alta. Dacă două intrări trebuie să descrie același obiect, alegerea sursei pentru prima restrânge sursele valide pentru a doua. Propun ca modelul să vadă legăturile deja alese când o prezice pe următoarea. Astfel poate construi treptat un apel fără să enumerăm toate combinațiile posibile. Când mai multe variante rămân plauzibile, le păstrăm separat până avem suficiente informații pentru a decide.

**Cum evităm să depindem de prima alegere.** Modelul poate deschide un subscop precizând ce rezultat lipsește, pentru ce subiect și în ce rol, chiar dacă metoda nu e încă disponibilă. Poate selecta mai multe încercări de calcul izolate. Executorul verifică numai variantele alese și întoarce dovezi ori erori. proceduralVSA decide ce încercări interne continuă. vsaLLM decide dacă mai cere o rezolvare sau încheie turul. Încercările nu pot produce efecte în sesiune. Epuizarea resurselor nu dovedește că nu există soluție.

**Ce păstrăm între decizii.** Starea de execuție păstrează graful apelurilor și rezultatele. `workingMemory` prezintă pentru alegerea curentă scopul, intrările deschise, rezultatele relevante și metodele disponibile. După un rezultat nou putem relua căutarea pentru ce a rămas de rezolvat. Modelul poate cere detalii prin referințe, fără să primească din nou toate datele procesate. `sessionState` păstrează scopurile care continuă în conversație și informațiile confirmate. `history` păstrează ce s-a întâmplat. O valoare intermediară nu devine automat un fapt despre lume.

### Ce trebuie să învețe rețeaua

**Alegerea circuitului și legarea argumentelor sunt probleme diferite.** Chiar dacă am găsit toate circuitele necesare, mai trebuie învățat ce rezultat intră unde. Potrivirea tipurilor elimină unele erori. Pentru alegerea între valori de același tip contează rolul, subiectul, relația cu scopul, condițiile în care rezultatul este valabil și ce anume dovedește.

Din programe verificate extragem și metodele reutilizabile, și relațiile dintre apeluri. Pentru fiecare decizie învățăm ce metodă poate contribui, ce intrări se pot lega de rezultate deja disponibile, ce trebuie construit în continuare și când scopul a fost îndeplinit. Codul arată dependențele calculului. Interpretarea cererii și alegerea acelor dependențe în situații noi rămân problema de învățare.

O combinație verificată care reapare în soluții diferite poate deveni ea însăși un circuit în `proceduralMemory`. Păstrăm legăturile interne, declarăm ca parametri intrările care vin din exterior și precizăm rezultatele pe care restul planului le poate folosi. Astfel, la nivelul următor, același mecanism poate alege între o operație elementară și o metodă compusă.

**Responsabilitatea pentru un calcul** revine modelului care l-a ales. Deosebim deducțiile pornite din informații noi de rezolvările pornite dintr-o cerere explicită.

**Unde suntem azi.** vsaLLM poate deja folosi firele rezultate dintr-un apel la decizia următoare din același fragment. `workingMemory` se construiește la începutul fragmentului. Graful comun al subproblemelor, identificarea intrărilor rămase deschise și reluarea căutării pe baza rezultatelor sunt propuneri de implementat.

---

## Detalii de proiectare

### Ce se schimbă în arhitectura cognitivă

| Memorie | Întrebarea la care răspunde | Exemplu |
|---|---|---|
| `knowledgeBase` | Ce știm despre lume? | Ce înseamnă o durată, o dependență și o unitate de măsură. |
| **`proceduralMemory`** | Cum am putea rezolva problema? | Circuite pentru ordonarea lucrărilor, verificarea unui plan și căutarea între alternative. |
| `sessionState` | Care este situația actuală și ce mai avem de făcut? | Doi oameni disponibili, B a început, mai trebuie explicată întârzierea. |
| `history` | Ce s-a întâmplat efectiv? | Cererea inițială, planul calculat, obiecția utilizatorului și corecția. |
| `workingMemory` | Ce este relevant pentru alegerea curentă? | Scopul activ, premisele, două proceduri posibile și motivul pentru care una nu se aplică. |

`proceduralMemory` este o colecție distinctă de circuite SOP Lang. `knowledgeBase` rămâne sursa faptelor și a conceptelor la care se referă circuitele. Pot folosi aceeași infrastructură de stocare. O procedură descrie intrările și rolurile lor, rezultatul promis, condițiile de aplicare, corpul executabil, versiunea, proveniența, verificările și modurile cunoscute de eșec. Păstrăm separat experiența unei execuții și regula care se poate generaliza din ea.

### Cum rezolvăm o cerere

1. **Reading** păstrează cererea, relațiile și referințele din firele soplang-nlu.
2. **Retrieval** selectează informațiile și metodele candidate pentru predicția curentă.
3. **Deduction** folosește `deductionVSA` pentru a selecta proceduri de deducție și premise. Putem repeta la apariția unor consecințe noi. Nu reluăm la nesfârșit aceeași deducție pe aceleași date.
4. **Decision** aparține vsaLLM. Alege scopul, poate răspunde pe baza informațiilor disponibile, poate cere lămuriri sau poate delega rezolvarea.
5. **Execution** execută acțiunea aleasă. În `solve`, `proceduralVSA` selectează procedurile și argumentele. Executorul rulează circuitele și raportează dovezile și limitele lor.
6. **Update** păstrează efectele autorizate și leagă rezultatul de scopul pentru care a fost calculat. Următoarea decizie vede ce s-a rezolvat, ce trebuie comunicat și ce a rămas deschis.

### Cum folosim exemplele când nu avem programul

Putem învăța și din perechi de intrări și rezultate. În pregătirea datelor căutăm compoziții ale operațiilor elementare și ale procedurilor deja învățate. Dinspre rezultat căutăm ce l-ar putea produce. Dinspre intrări păstrăm calculele intermediare care ar putea fi refolosite. Dacă avem urme de execuție, ele restrâng căutarea. Păstrăm alternativele care explică observațiile. Dacă două ipoteze se comportă diferit pe alte intrări, putem cere codului nostru de referință rezultate tocmai pentru acele intrări.

Costul căutării poate crește foarte mult. De aceea folosim și programe complete, din care avem direct dependențele. Dacă exemplele nu disting ipotezele, păstrăm incertitudinea. Nu alegem de mână algoritmul pe care speram să îl învețe.

### Granița dintre limbaj și proceduri

O operație elementară trebuie să poată fi definită independent de problema utilizatorului. Refolosim din jsMiniBrain semantica funcțiilor, a controlului execuției și a circulației valorilor. Nu ascundem un algoritm complet într-o operație a interpretorului, într-o concluzie pregătită în `Deduction` sau într-un apel la o implementare externă. Înaintea extragerii publicăm inventarul operațiilor de bază și îl păstrăm stabil. O procedură descoperită trebuie să poată fi desfăcută până la aceste operații. Dacă o operație veche include un algoritm, îi analizăm implementarea ca material de antrenare. Nu îl reintroducem printr-o traducere specială a numelui operației.

Folosim codul actual pentru generarea problemelor și pentru verificări independente, în afara execuției noului model. Dacă o funcție existentă a fost folosită pentru a produce exemple, marcăm originea lor. Când acestea sunt doar intrări și ieșiri, nu le atribuim o succesiune inventată de apeluri. Când avem execuții, distingem dependențele observate pe acele intrări de comportamentul general al programului. O definiție creată în conversație rămâne locală.

### Cum accesează un circuit sistemul cognitiv

**Metoda poate primi ca argument o sursă de informații.** Un circuit poate avea nevoie de o valoare cunoscută la începutul apelului sau de o relație pe care va trebui să o consulte pentru obiecte descoperite în timpul calculului. Al doilea caz este esențial pentru algoritmi generali.

Propun o interfață comună, prin referințe SOP Lang. Numele de mai jos descriu roluri. Schema efectivă rămâne de proiectat.

| Ce poate primi circuitul | Ce permite |
|---|---|
| O valoare sau o colecție identificată | Folosește fapte din `knowledgeBase`, starea confirmată din `sessionState`, un episod din `history` sau un rezultat intermediar vizibil în `workingMemory`. |
| Acces la o relație precisă, doar pentru citire | Circuitul poate calcula pe parcurs cheile după care citește. Relația, domeniul permis și versiunea datelor sunt fixate la apel. Rezultatele păstrează referințele, sursele, ipotezele și eventualele lipsuri. |
| O altă procedură învățată | Aplică funcția aleasă explicit de modelul responsabil sau deja legată în definiția verificată. Poate astfel folosi aceeași metodă cu alte transformări ori criterii. |
| O concluzie susținută de `Deduction` | Folosește ce s-a stabilit, cu premisele și limitele sale. O implicație încă nedovedită rămâne deschisă. |

**Ce rămâne în afara circuitului.** vsaLLM indică scopul și limitele permise. Fiecare specialist alege procedurile și sursele pentru operația sa. O citire printr-o relație deja primită este parte din execuția circuitului. Dacă apare nevoia unei alte surse, a unei deducții noi sau a unei metode încă nealese, circuitul poate returna rezultatul parțial și intrarea care lipsește. Păstrăm locul de reluare. `Retrieval` și `Deduction` pot pregăti noi posibilități, iar modelul responsabil decide cum continuă. O schimbare de scop revine la vsaLLM. Circuitul nu primește acces liber la text, la alte unelte sau la scrieri în sesiune.

**Ce învățăm din cod.** Identificăm citirile de date separat de calculele făcute cu ele. Unde sursa poate varia fără să schimbe metoda, o transformăm într-un parametru. La antrenare păstrăm și alegerea sursei, și citirile efectiv cerute, inclusiv cele motivate de rezultate intermediare. Verificăm reutilizarea aceleiași metode cu surse diferite care oferă aceeași relație. Un acces arbitrar la cod extern rămâne o dependență nereprezentată.

**Ce avem deja.** În jsMiniBrain există referințe între operații, funcții, condiții, iterații cu stare și urme de execuție. Căutarea în catalog este disponibilă politicii care construiește programul. Interpretorul nu are încă interfața de mai sus. Refolosim semantica de calcul și legăturile dintre valori. Nu preluăm întreg meniul de operații ca vocabular elementar.

### Ce producem dintr-un lot de antrenare

1. **Proceduri.** Comparăm structurile mai multor soluții și extragem automat părțile comune. Verificăm fiecare circuit în mai multe soluții. O formulare nouă a aceleiași probleme poate da date de antrenare fără să dubleze biblioteca.
2. **Exemple pentru deducție și rezolvare.** Păstrăm separat premisele pentru `derive` și obiectivele pentru `solve`, metodele vizibile, legăturile justificate și rezultatele efective. O metodă utilă pe care selecția a omis-o semnalează o problemă de vizibilitate.
3. **Exemple pentru conversație.** vsaLLM învață să folosească rezultatele disponibile, să identifice cerințele care au nevoie de rezolvare, să le delege și să comunice răspunsul. Nu îi dăm ca adevăr un rezultat viitor.

Din prima etapă, fiecare procedură din memoria comună trebuie să rezulte din procesul de învățare. Dacă n-am putut extrage o metodă, consemnăm unde s-a blocat procesul. Nu completăm biblioteca de mână.

### Cum păstrăm scopurile când se întrerupe conversația

**Controlul executiv** înseamnă aici să păstrăm scopul când ne întrerupe ceva, să putem abandona o strategie nepotrivită și să știm unde trebuie să revenim. Îi dăm lui vsaLLM o evidență explicită a scopurilor în `sessionState.goals`. Aceasta face parte din starea sesiunii. Specialiștii nu pot închide singuri un scop al conversației.

> „Spune-mi când terminăm proiectul și de ce.”
>
> „Câți oameni sunt disponibili?”
>
> „Înainte de asta, ce înseamnă drumul critic?”
>
> „Este un lanț de lucrări care depind una de alta. Cel mai lung astfel de lanț ne spune cât va dura proiectul cel puțin.”
>
> „Suntem doi.”

Ultima replică trebuie să completeze problema inițială. Explicația despre drumul critic a întrerupt-o temporar. Avem de livrat și o durată, și o justificare. Un calcul reușit poate rezolva prima parte lăsând-o pe a doua încă deschisă. La fel, în „Hello! I am Max! Who are you?”, memorarea numelui nu răspunde întrebării despre asistent.

[Exemplul complet cu resurse limitate](#8-algoritmii-generali-și-locul-unde-se-termină-traducerea-automată) · [Cum traducem codul în date de antrenare](#7-cum-traducem-automat-codul-în-exemple-pentru-arhitectura-cognitivă)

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

Presupunem că etapa de învățare a produs deja circuitele reutilizabile din acest exemplu. El descrie cum ar fi folosite. Nu introducem aceste definiții în biblioteca inițială.

1. Modelul alege să numere clienții care îndeplinesc o condiție. A găsit în `proceduralMemory` un circuit general care primește o colecție și o funcție de verificare. Știe să numere orice fel de obiecte.
2. Leagă prima intrare de clienții din sesiune. A doua cere o funcție care primește un client și spune dacă se califică. Aici avem prima problemă mai mică.
3. Modelul alege să combine două condiții. Clientul trebuie să fie din România și să fie valoros. Prima se poate construi din comparația a două valori. Pentru a doua, modelul folosește definiția dată de interlocutor.
4. Definește un circuit reutilizabil pentru „valoros”. Identifică separat numărul minim de comenzi, pragul de cheltuieli și cele două comparații. Egalitatea se acceptă numai la numărul de comenzi.

Planul poate rămâne incomplet cât timp modelul se ocupă de una dintre intrări. Un subplan poate fi folosit în mai multe locuri. De aceea, structura generală este un graf.

### De jos în sus, compunem și executăm

Mai jos este o reprezentare pentru cititor a circuitelor propuse. Numele sunt alese pentru explicație. Modelul ar indica fire SOP Lang prin referințe.

```text
regulaValorii(minimComenzi, prag) =
    client ↦ client.comenzi >= minimComenzi ȘI client.cheltuieli > prag

regulaSelecției(țară, minimComenzi, prag) =
    client ↦ client.țară = țară ȘI regulaValorii(minimComenzi, prag)(client)

raport(clienți, țară, minimComenzi, prag) =
    numărăDacă(clienți, regulaSelecției(țară, minimComenzi, prag))
```

Semnul `↦` introduce funcția care verifică un singur client. `regulaValorii` este definiția generală. `regulaValorii(3, 1000 €)` produce o funcție configurată pentru aceste două valori. `numărăDacă` furnizează pe rând clienții funcției de selecție.

Executorul verifică mai întâi dacă definițiile se potrivesc. Apoi pornește de la `raport` și cere valorile de care are nevoie. Condiția se aplică fiecărui client. Rezultatele urcă spre apelant. O ramură condițională nefolosită nu se execută.

Răspunsul este **doi clienți, Ana și Vera**. `proceduralVSA` a ales regula o dată. Executorul o aplică de cinci ori. Dacă lista are un milion de rânduri, definiția rămâne aceeași. Costul execuției crește cu datele, iar limitele practice trebuie raportate.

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

Rețeaua învață **să aleagă între circuitele pe care le vede**. Meniul de tooluri rămâne stabil. `Retrieval` aduce din `proceduralMemory` și din definițiile locale din `sessionState` descrieri scurte ale circuitelor relevante. `knowledgeBase` oferă concepte și relații. `workingMemory` include și definițiile tocmai construite. O descriere spune ce face circuitul, ce intrări cere, ce condiții aplică și de unde provin. Corpul complet se deschide când trebuie construit, explicat sau corectat.

Tipurile singure sunt insuficiente. „Client valoros” și „client cu datorii” pot avea exact aceleași tipuri de intrare și ieșire. Modelul trebuie să vadă criteriul care le deosebește. În vsaLLM actual, o referință primește o adresă internă. Adresa singură nu transmite sensul funcției. Trebuie să legăm alegerea de conținutul descrierii și de firele sursă, inclusiv la antrenare.

Folosirea imediată a unei funcții create în sesiune și învățarea neuronală sunt două lucruri diferite. Prima cere o referință disponibilă. A doua cere antrenare pe multe situații în care funcția potrivită diferă. O definiție privată nu se publică automat în baza comună.

## 3. Ce decide modelul și ce face executorul

Propun patru acțiuni și o declarație explicită pentru fiecare parametru al unei funcții noi. Acestea sunt semnificațiile acțiunilor, încă nu o schemă definitivă.

| Acțiune în `solve` | Ce alege `proceduralVSA` | Ce întoarce executorul |
|---|---|---|
| `use` | Locul din plan și circuitul existent pe care îl va folosi acolo | Un apel cu intrările circuitului, fiecare cu identitate proprie. |
| `define` | Locul unde e nevoie de o funcție nouă și rezultatul cerut | O definiție locală în lucru. |
| ↳ `param` | Tipul fiecărei intrări și sursa care îi explică rolul | O intrare identificabilă în definiție. Se poate repeta de câte ori este nevoie. |
| `bind` | Intrarea exactă și sursa valorii, care poate fi un parametru, o dată, un rezultat sau chiar o funcție | Legătura verificată sau motivul precis al respingerii. |
| `run` | Apelul complet pe care dorește să îl evalueze | Rezultat verificabil, informație lipsă sau eroare localizată. |

`bind` poate transmite funcția însăși, dacă se potrivește cu tipul cerut. `use` construiește un apel al cărui rezultat va ajunge la destinație. Rezultatul poate fi la rândul lui o funcție. `run` pornește evaluarea. Parametrul declarat `prag` este intenționat variabil. O valoare absentă din date este necunoscută. O intrare încă necompletată reprezintă lucru rămas. Cele trei situații trebuie să ajungă distinct la model.

**Concret, pentru a număra**, modelul alege `use(numărăDacă)`, leagă lista, deschide `define` pentru condiția care lipsește, apoi folosește aceleași operații în interior. Când definiția este completă și validă, modelul o poate alege ca întreg. Un apel complet rămâne disponibil până când modelul cere execuția. Pentru o corecție, modelul indică legătura sau subcircuitul înlocuit. Se creează o versiune nouă și se refac numai rezultatele dependente.

**Ce se întâmplă la al doilea raport?** Modelul poate cere suma cheltuielilor în Franța folosind `regulaSelecției(Franța, 3, 2000 €)`. Din tabel rezultă 2.200 €. Definiția reutilizabilă depinde numai de intrările declarate și de circuitele indicate explicit. Funcția configurată își păstrează argumentele proprii. Nu rămâne nicio trimitere la o variabilă temporară din primul raport.

**Cum corectăm?** Când modelul indică o definiție pentru revizie, `Retrieval` îi expune corpul în `workingMemory`. Modelul alege comparația de înlocuit și îi specifică operanzii. Executorul copiază doar partea afectată până la rădăcină. Păstrează intacte versiunile folosite inițial. Modelul trebuie să aleagă explicit atât salvarea regulii noi în `sessionState`, cât și folosirea ei într-un nou apel, dacă ambele sunt cerute.

### Cât prezice rețeaua dintr-o dată

În prima versiune, modelul trebuia să decidă pe rând ce nod deschide și ce leagă la fiecare intrare. Am ajuns la 11 pași doar pentru o parte din exemplu. **Unitatea pe care vrem să o prezică este apelul unui circuit cu argumentele lui.** Cele patru acțiuni descriu ce se poate face. Legăturile noi pot fi alese odată cu apelul. `bind` rămâne util când ceva se poate completa abia ulterior.

Cum putem face asta cu aceeași rețea? Întâi alege circuitul. Apoi, pentru fiecare parametru al lui, aceeași parte a rețelei primește descrierea parametrului, cererea și sursele disponibile. Prezice de unde ia valoarea sau indică faptul că are nevoie de un subplan. Se pot calcula în paralel alegerile independente. În felul acesta nu trebuie să modificăm rețeaua când apare o funcție cu mai mulți parametri. Aceasta este o modificare propusă pentru vsaLLM. Astăzi fiecare tool are o listă fixă de argumente.

De exemplu, o funcție generală `comparăDupă` primește o proprietate, o comparație și un reper. Întoarce o funcție care verifică un obiect. `ambele` primește două asemenea funcții și întoarce o funcție care cere ca ambele verificări să reușească. Acestea ilustrează ce ar putea descoperi sistemul în soluții diferite.

```text
A = comparăDupă(comenzi, ≥, minimComenzi)
B = comparăDupă(cheltuieli, >, prag)
V = ambele(A, B)
R = comparăDupă(țară, =, țaraCerută)
C = ambele(V, R)
N = numărăDacă(clienți, C)
```

În acest exemplu, modelul alege ce proprietate, comparație și parametru intră în fiecare apel. `V` este rezultatul funcției `regulaValorii` pentru parametrii declarați. Alegerea lor ca parametri, valorile inițiale 3 și 1.000 €, asocierea regulii cu formularea utilizatorului și decizia de a executa sunt de asemenea ale modelului. Cele șase rânduri arată expresiile construite. Nu sunt o măsurătoare a numărului de decizii.

Dacă `V` este deja definit, primele trei expresii dispar din sarcina curentă. Dacă utilizatorul spune „peste media tuturor clienților”, reperul devine un subplan de calcul. Modelul construiește doar partea nouă. Corectarea lui „peste” în „cel puțin” poate indica expresia prin fragmentul de origine. Dacă există mai multe potriviri, alegerea rămâne la model.

Un rezultat cu un singur candidat vizibil poate fi totuși greșit. `Retrieval` poate rata funcția potrivită. De aceea nici alegerea argumentelor, nici pornirea execuției nu devin automate când rămâne un singur candidat. Executorul poate urma o legătură deja aleasă și valida o semnătură. Nicio regulă scrisă de mână nu transformă formularea vizitatorului într-un program gata rezolvat.

La evaluare separăm reluările rețelei, alegerile de circuite, alegerile de argumente și munca mecanică a executorului. Mai puține apeluri succesive pot reduce propagarea greșelilor. Pot și să concentreze prea multe alegeri dificile într-un singur pas.

## 4. Cine coordonează nivelurile

**vsaLLM stabilește ce trebuie rezolvat.** În `solve`, `proceduralVSA` poate folosi direct un circuit sau lega mai multe apeluri. Executorul păstrează dependențele și întoarce rezultatul sau ce lipsește. Doar vsaLLM poate cere lămuriri interlocutorului.

- **Planificare de sus în jos.** Plecăm de la rezultatul cerut. Fiecare intrare neacoperită poate deveni o problemă mai mică.
- **Construcție de jos în sus.** „Pentru mine, un client valoros este…” poate introduce o definiție înainte să existe vreo întrebare despre ea. O altă cerere o poate folosi mai târziu.
- **Alternare.** Când un subplan arată că lipsesc date sau că alegerea inițială era nepotrivită, modelul poate reveni la părinte, propune altă construcție sau cere informația lipsă.

`Reading` păstrează sintaxa din soplang-nlu. `Retrieval` caută definiții și dovezi. `Deduction` verifică relații și condiții, păstrând diferența dintre fals și necunoscut. `Decision` alege acțiunea și eventual obiectivul pentru `solve`. `Execution` rulează circuitele. `Update` păstrează istoricul și aplică scrierile autorizate. Datele confirmate și definițiile locale salvate stau în `sessionState`. `history` păstrează legătura cu execuțiile anterioare.

Un circuit de calcul nu poate salva pe ascuns date despre utilizator, răspunde în locul modelului sau declanșa alte unelte cu efecte externe. Salvarea se face printr-un apel explicit, cu subiectul și valoarea indicate. Dacă lipsesc cheltuielile unui client eligibil după celelalte criterii, răspunsul arată ce se știe și ce rămâne incert.

### 4.1 Când poate un circuit să folosească rezultatul altuia

- **Identitatea.** O ieșire păstrează apelul, intrările și subiectul despre care s-a calculat. Mai multe rezultate despre același subiect pot fi legate prin aceeași referință. Dacă provin din colecții separate, modelul alege criteriul de asociere. Poziția în listă și egalitatea valorilor nu stabilesc în sine identitatea.
- **Sensul.** O procedură își declară condițiile și ce poate garanta. Un rezultat poate fi suficient pentru un subscop și insuficient pentru altul. Păstrăm răspunsul parțial, ce s-a demonstrat, ce lipsește și motivul opririi. O valoare necunoscută poate avea limite cunoscute numai dacă premisele le justifică. Algoritmul poate schimba metoda internă numai păstrând obiectivul ales de model.
- **Ipotezele.** O simulare poate schimba ori ascunde un singur atribut fără să modifice situația reală. Fiecare rezultat păstrează ipoteza și sursele de care depinde, inclusiv versiunea unei colecții folosite în întregime. O corecție retrage doar justificările care și-au pierdut suportul. Retragerea unei premise nu dovedește contrariul ei.
- **Execuția.** O intrare deschisă permite continuarea planificării. Un apel nu se execută cu argumente obligatorii omise, chiar dacă există un singur candidat. După alegerea execuției, numai dependențele explicite ale circuitului pur permit calculul automat al pașilor interiori.
- **Răspunsul.** Modelul indică ce scopuri acoperă răspunsul. Separăm rezultatul calculat de informația comunicată efectiv. O propoziție poate conține mai multe cerințe. Un apel nu marchează drept folosite toate propozițiile din fragment. Nici acoperirea tuturor propozițiilor nu dovedește că toate cerințele au primit răspuns.

## 5. Cum învățăm să alegem o procedură

**Trei modele au decizii distincte.** `deductionVSA` pornește de la fapte, `proceduralVSA` pornește de la scopul primit, iar vsaLLM conduce conversația. Fiecare primește o selecție de informații potrivită predicției sale.

### 5.1 Cum funcționează căutarea

O cerere precum „Care este planul **cel mai rapid**?” poate semăna aproape perfect cu „Dă-mi **un plan posibil**”. Un algoritm care găsește o soluție fezabilă poate răspunde la a doua. Pentru prima trebuie să știm și dacă există o soluție mai bună. Invers, alocarea unor oameni la lucrări și a unor utilaje la comenzi pot avea aceeași structură, deși vocabularul diferă. În cercetările despre analogie, asemănarea aparentă a ajutat la reamintire, iar relațiile comune au contat mai mult în aprecierea validității transferului. [Gentner, Rattermann și Forbus](https://pubmed.ncbi.nlm.nih.gov/8243045/)

- **Găsire.** Codificăm o dată descrierea fiecărei proceduri. Pentru cerere folosim citirea curentă, scopul disponibil, ce rezultat trebuie să primească apelantul și referințele vizibile. La prima trecere, scopul poate fi încă necunoscut. Nu îl furnizăm din soluția de referință.
- **Verificarea potrivirii.** Comparăm rolurile, relațiile, unitățile, ipotezele, efectele permise și garanția rezultatului. Oferim modelului alternative, condiții neîndeplinite și posibilitatea că niciuna nu servește scopului. La început propunem doar metodele și condițiile lor, fără argumente precompletate.
- **Alegere.** Modelul specializat alege procedurile și legăturile pentru operația sa. vsaLLM decide ce cere, ce spune și ce efecte autorizează.
- **Învățare.** Dintr-o stare de antrenare obținem exemple pozitive pentru fiecare procedură verificată care a contribuit la soluție. O metodă asemănătoare cu o condiție demonstrabil încălcată constituie un contraexemplu. O procedură pe care n-am încercat-o rămâne neetichetată. Ascundem numele, schimbăm domeniul și folosim și cereri pentru care nu se potrivește nicio procedură disponibilă.

### 5.2 Ce lipsește din mecanismele cognitive

Folosim cercetarea despre memorie ca inspirație. Distincția dintre fapte, evenimente și deprinderi susține separarea rolurilor. Un circuit pe care îl putem inspecta și edita este însă o alegere inginerească. [Cercetări despre sistemele de memorie](https://pubmed.ncbi.nlm.nih.gov/23964880/)

**1. Controlul executiv și reluarea scopurilor.** Memoria de lucru, inhibarea reacției nepotrivite și flexibilitatea sunt funcții executive importante. Reactivarea unei intenții întrerupte depinde și de indiciile disponibile ulterior. [Diamond](https://pubmed.ncbi.nlm.nih.gov/23020641/) · [Altmann și Trafton](https://doi.org/10.1207/S15516709COG2601_2)

Pentru fiecare scop ales de model păstrăm cererea sursă, rezultatul promis, părintele, dependențele, ce așteptăm de la interlocutor, dovada obținută și ce i-am comunicat. O întrebare despre numărul de oameni rămâne legată de scopul ei chiar după o întrerupere. Dacă apar două întrebări la care „doi” ar fi un răspuns posibil, modelul le vede pe ambele și poate cere o precizare. `STOP` încheie deciziile curente. Un scop blocat poate aștepta până la o replică ulterioară.

Există o limită importantă. Un registru păstrează numai scopurile observate de model. Pentru omisiuni de la prima citire, modelul trebuie să vadă și fragmentele rămase fără o legătură cu un efect sau cu un răspuns. Îl antrenăm să distingă o întrebare omisă de o explicație care nu cere nicio acțiune. Nu inventăm scopuri automat din fiecare propoziție.

**2. Monitorizarea rezultatului, o parte din metacogniție.** Încrederea și corectitudinea pot fi diferite. [Fleming](https://pubmed.ncbi.nlm.nih.gov/37722748/)

La planificarea din secțiunea 8, un plan de 13 ore poate fi valid, deși există unul de 10. Verificăm separat dacă procedura se aplică, dacă a rulat, dacă rezultatul respectă constrângerile și dacă justifică exact afirmația cerută. Oprirea căutării din lipsă de resurse lasă optimul nedemonstrat. O nouă încercare care repetă aceeași alegere pe aceleași date trebuie să fie vizibilă ca atare. proceduralVSA poate schimba metoda pentru același scop. vsaLLM decide dacă cere date sau comunică limita.

**3. Memoria sursei.** Pentru a folosi corect o amintire contează și de unde provine. [Johnson, Hashtroudi și Lindsay](https://pubmed.ncbi.nlm.nih.gov/8346328/)

„Dacă B a început deja?” produce o simulare. „B a început deja” poate actualiza situația reală. „Ai presupus greșit că B a început” contestă o premisă. Păstrăm separat sursa și statutul fiecărei afirmații. Când se schimbă o premisă, invalidăm numai concluziile care și-au pierdut sprijinul. În prima etapă folosim `history` pentru experiențele concrete și evităm un al doilea jurnal.

### 5.3 Ce rămâne deducție și ce devine procedură

`Deduction` poate stabili din premise că între două orașe există o legătură printr-un al treilea. Dacă utilizatorul cere traseul cel mai rapid sau cel mai ieftin, criteriul de optimizare trebuie să fie ales de vsaLLM. Verificarea condițiilor și execuția pot folosi aceleași operații elementare. Nicio procedură arbitrară recuperată din memorie nu pornește automat în `Deduction`. Uneltele nu au voie să înlocuiască obiectivul selectat.

Astăzi există o singură întrebare deschisă generală în sesiune, mai multe propuneri de corecție și un calcul al acoperirii după oprire. La anumite întrebări despre grafuri, codul poate identifica obiectivul și executa calculul înainte de `Decision`. În evaluarea viitoare separăm rezultatele pregătite de deducție de alegerile efective ale vsaLLM. În arhitectura propusă eliminăm orice astfel de decizie anticipată pentru calculele învățate. Aceste constatări provin din citirea codului. Nu avem încă o măsurătoare a efectului lor.

**Exemplu pentru verificarea întregului mecanism.** Într-o rețea complet descrisă, A–C costă 9, A–B costă 2, B–C costă 3.

- „Pe unde trec prin cele mai puține legături?” între A și C cere drumul direct, o legătură.
- „Și cel mai ieftin?” păstrează extremitățile, schimbă obiectivul și dă A–B–C, cost 5.
- „Dacă nu știm costul B–C?” lasă disponibil drumul direct. Nu mai avem dovada că el este cel mai ieftin. Nici nu ștergem prețul confirmat din sesiune pentru o ipoteză.

În acest exemplu vsaLLM indică obiectivul și extremitățile. `proceduralVSA` alege metoda care le respectă. Executorul nu poate schimba criteriul doar fiindcă apar costuri.

### 5.4 Cum acumulăm experiență

O soluție construită în sesiune poate fi salvată local printr-o decizie explicită. Pentru colecția comună, învățăm din date de antrenare permise, extragem partea reutilizabilă, verificăm intrările, condițiile și eșecurile în alte situații, apoi publicăm o versiune controlată a procedurii. Păstrăm rezultate agregate pe tipuri de probleme. Conversațiile private, soluțiile de evaluare și răspunsurile gata calculate rămân în afara colecției comune. La evaluare înghețăm versiunile procedurilor și ale modelelor.

### 5.5 Ce măsurăm separat

Urmărim dacă exista o metodă potrivită, dacă a fost găsită, dacă modelul a ales-o și a legat corect argumentele, dacă a obținut dovada necesară și dacă a răspuns tuturor cerințelor fără modificări necerute. Comparăm cu și fără căutare învățată pe aceeași colecție și cu aceeași politică de decizie. Verificăm explicit întreruperi, ipoteze, corecții și metode familiare care nu se mai aplică. O metodă absentă din memorie cere altă intervenție decât o metodă vizibilă pe care modelul a ignorat-o.

Rezervăm familii independente înainte de extragerea procedurilor. Variantele apropiate ale aceleiași probleme rămân împreună. La antrenare putem verifica separat cât de bine compune modelul când biblioteca vizibilă a fost construită fără familia problemei curente. Refolosirea unei metode generale este scopul sistemului. Raportăm separat recunoașterea unei metode cunoscute și construirea unei combinații noi.

Cu aceiași candidați schimbăm ordinea și verificăm dacă modelul știe să respingă o primă sugestie greșită. O metodă adăugată artificial în lista vizibilă servește doar la diagnostic. Căutarea întreruptă lasă existența soluției nedeterminată.

## 6. Cum vom ști că ideea este bună

**Proba decisivă.** După antrenare, interlocutorul introduce două reguli noi cu aceeași semnătură. Schimbăm numele, ordinea și poziția definițiilor. Cerem o a treia funcție care le combină, o aplicăm pe date noi, apoi modificăm o singură regulă și cerem explicația rezultatului anterior. Verificăm dacă modelul a ales funcțiile potrivite, dacă le-a refolosit și dacă a păstrat separat rezultatele vechi și noi.

Comparația corectă permite și variantei cu operații imediate să refolosească toată succesiunea anterioară schimbând un argument. Câștigul mai interesant ar fi ca modelul să ia o regulă definită pentru primul raport și să o folosească drept parte dintr-o soluție diferită. De exemplu, să compare între țări proporția de clienți valoroși, fără să reconstruiască definiția.

Pentru antrenare pornim de la circuite verificate și construim conversații care cer definirea, alegerea, compunerea și revizuirea lor. Ascundem pe rând o definiție, schimbăm un parametru, introducem alternative plauzibile sau dăm un rezultat anterior greșit. Urmărim decizia efectivă la fiecare nivel. Rezervăm familii întregi de circuite și conversații scrise independent pentru evaluare.

**Înainte de implementare**, reviewerii trebuie să poată descrie cu aceeași interfață o definiție nouă, două funcții de același tip, apeluri imbricate, o corecție locală și o întrebare de dialog fără calcul. Dacă pentru fiecare familie inventăm un tool nou sau modelul trebuie să refacă mereu corpul unei funcții cunoscute, propunerea nu și-a atins scopul.

[Planul general și controalele pentru evaluarea ulterioară](PLAN.md) · [Arhitectura cognitivă de astăzi](COGNITIVE-ARCHITECTURE.md)

## 7. Cum traducem automat codul în exemple pentru arhitectura cognitivă

**Codul ne dă o soluție. Din cerere și din rularea reală a mecanismelor cognitive obținem informația pe care modelul o avea când trebuia să aleagă acea soluție.** Putem construi ambele părți fără un LLM. Înregistrăm separat ce este demonstrat de cod și ce ordine de construcție am ales noi pentru antrenare.

### Un exemplu de la cod la decizia modelului

Să presupunem că problema spune „Prima etapă a durat două ore, iar a doua 95 de minute. Cu câte minute a fost mai lungă prima?” Soluția furnizată este `return ore * 60 - minute`. Iată două fire din reprezentarea intermediară folosită deja de compilatorul vechi. Sunt un fragment ilustrativ, cu parametrii și constanta declarați separat.

```text
@node.1 js-ir.node fn=$fn.1 op=arith_mul family=compute out_type=num a=$var.1 b=$lit.1
@node.2 js-ir.node fn=$fn.1 op=arith_sub family=compute out_type=num a=$node.1 b=$var.2
```

Compilatorul poate demonstra ordinea operanzilor, legătura dintre rezultate și faptul că programul folosește 60. Originea lui 60 ca raport între unități trebuie stabilită separat.

| Ce se întâmplă | Ce folosim pentru antrenare |
|---|---|
| `Reading` citește cererea cu soplang-nlu. | Verificăm dacă sunt vizibile ambele durate, unitățile și legătura fiecărei durate cu etapa sa. |
| `Retrieval` caută în `knowledgeBase`, `proceduralMemory`, `sessionState` și `history`. `Deduction` poate verifica relația dintre unități. | Păstrăm exact ce a ajuns în `workingMemory`, inclusiv alternativele. Codul de referință rămâne în afara acestei memorii. |
| Construim eticheta pentru `Decision`. | Dacă există rezultatul unei conversii alese anterior pe aceleași date, îl putem refolosi. Dacă există numai relația dintre unități, putem construi conversia folosind-o. Dacă nu avem o sursă vizibilă pentru 60, marcăm lipsa. |
| `Execution` execută apelul de referință în mediul de antrenare. | Următoarea decizie poate indica rezultatul real de 120 de minute. Scăderea folosește 120 ca primul argument și 95 ca al doilea. |
| Verificăm rezultatul și aplicăm `Update`. | Rezultatul trebuie să fie 25 de minute. O operație de calcul nu autorizează salvarea vreunei preferințe personale. |

Dacă rezultatul provine dintr-un apel ales anterior și premisele lui sunt încă valabile, modelul poate indica acel rezultat. Nu pregătim dinainte scăderea cerută în `Deduction`.

### Cum generăm multe situații utile din același program

- **Definire.** Dacă problema cere o funcție pentru argumente viitoare, păstrăm parametrii liberi. Nu inventăm valori concrete din exemplele ascunse.
- **Compunere.** Identificăm subcircuite care se repetă în soluții diferite din antrenare. Când o parte sigură și verificată există deja în biblioteca comună, putem învăța alegerea ei. Când lipsește, putem învăța construcția din părți. Verificăm de fiecare dată soluția recompusă.
- **Alegerea argumentelor.** Păstrăm variante în care două valori au același tip. Verificăm dacă inversarea ordinii sau schimbarea unei singure intrări modifică rezultatul cum trebuie.
- **Reluare.** Dacă avem două cereri succesive și soluțiile lor, comparăm circuitele pentru a afla ce a rămas identic. Al doilea pas primește istoricul și rezultatele produse efectiv de primul. O problemă izolată nu dovedește cum s-ar fi desfășurat o conversație.
- **Corectare.** O execuție eșuată poate da un exemplu de reparare numai dacă eroarea este vizibilă și varianta corectată trece verificări noi. Marcăm separat greșelile introduse artificial.

**Nu toate perechile text–cod au aceeași valoare.** Un comentariu și o funcție pot ajuta la căutare. Un program cu teste poate ajuta la verificarea unui circuit. Un dialog cu interogări executabile ajută la istoric și schimbarea cererii. Dintr-o singură funcție nu putem deduce că vizitatorul a acceptat o propunere, a cerut o explicație sau a autorizat memorarea.

În lotul vechi erau 877 de probleme originale MBPP și APPS între cele 2.619 construcții. Celelalte erau reformulări, exerciții auxiliare și exemple sintetice. Pentru noul lot vom raporta separat problemele originale, soluțiile, structurile de circuit distincte, cazurile verificate, conversațiile și deciziile de antrenare. [Surse candidate, cifre, riscuri și traseul tehnic](CIRCUITS.md#8-automatic-training-data-from-existing-programs). Nu am importat date noi.

## 8. Algoritmii generali și locul unde se termină traducerea automată

O pereche enunț–cod ne dă două capete. La un capăt avem ce a cerut omul, la celălalt un program care ar trebui să rezolve problema. **Legătura dintre fragmentele cererii, cunoștințele necesare și subcircuitele programului este informația lipsă.** O parte se calculează exact, o parte se învață din multe probleme, iar o parte poate rămâne nedeterminată.

### 8.1 Un exemplu în care un plan valid poate fi greșit

O echipă de doi oameni trebuie să termine lucrările cât mai repede. Odată începută, o lucrare nu se întrerupe. Lucrările pot începe la ora zero, imediat ce sunt îndeplinite toate condițiile.

| Lucrare | Durată | Oameni necesari simultan | După ce lucrare |
|---|---:|---:|---|
| A | 2 ore | 1 | — |
| B | 5 ore | 1 | — |
| C | 3 ore | 2 | A |
| D | 5 ore | 1 | C |

Dacă pornim A și B la ora zero, C așteaptă până la ora 5, apoi D se termină la ora 13. Dacă pornim doar A, putem face C între orele 2 și 5, apoi B și D simultan între 5 și 10. Lanțul A–C–D cere oricum 10 ore. Avem atât un plan realizabil, cât și dovada că **10 ore este minimul**.

Acum utilizatorul precizează „B a început deja și mai are cinci ore.” Cu aceleași durate și dependențe, soluția devine **13 ore**. Dacă propoziția începe cu „Și dacă…”, este o simulare. Dacă e o corectare a situației reale, trebuie actualizat faptul vizat. Un program de optimizare, singur, nu ne spune care dintre cele două replici a fost rostită.

### 8.2 Compilarea programului cu bucle și stare

Presupunem că autorul soluției explorează posibilitățile de a porni lucrări. Un program poate ține starea în mai multe liste, poate modifica listele în loc și apoi anula modificările la întoarcerea din recursie.

1. **Construim graful de control.** Din cod identificăm blocurile de instrucțiuni, ramurile, apelurile și revenirile. Legăm fiecare citire de operațiile care au produs valoarea citită. Din rezultatul cerut mergem înapoi pe aceste legături, inclusiv prin condițiile care au decis dacă o instrucțiune s-a executat.
2. **Facem starea explicită.** Fiecare actualizare produce o versiune a valorii. O buclă devine un circuit care primește starea la intrarea într-o iterație și produce starea următoare. Dacă două variabile desemnează aceeași listă, păstrăm identitatea memoriei comune. Dacă nu putem reprezenta efectele în siguranță, marcăm limita. Copierea naivă ar putea produce un alt program.
3. **Separăm definiția de execuția ei.** Fiecare funcție are parametri și rezultat. O revenire la aceeași funcție primește alte valori. Un milion de vizite la funcție nu cer un milion de apeluri prezise de rețea.
4. **Verificăm comportamentul.** Urmărim valorile la intrarea și ieșirea din fiecare bloc, apoi rezultatul întreg. Folosim cazuri care disting alternativele. Dacă verificăm doar proiecte în care este optim să pornești imediat toate lucrările disponibile, pierderea opțiunii de a aștepta rămâne invizibilă.

De exemplu, la terminarea unei lucrări, o buclă poate scădea numărul de predecesori rămași ai fiecărui succesor și îl poate adăuga în aceeași iterație la lista de lucrări disponibile. Compilatorul calculează ce se citește și ce se modifică. Așa descoperă ce trebuie transmis între iterații.

```text
pas((rămase, disponibile), lucrare) =
    n = rămase[lucrare] − 1
    r2 = actualizează(rămase, lucrare, n)
    d2 = dacă n = 0 atunci adaugă(disponibile, lucrare) altfel disponibile
    întoarce (r2, d2)

(rămase2, disponibile2) = fold(succesori, (rămase, disponibile), pas)
```

`fold` aplică același circuit de la un element la altul, transmițând perechea actualizată. Dacă am returna doar lista, o lucrare cu doi predecesori ar putea rămâne blocată după terminarea ambilor. Aici mecanismul general este analiza valorilor care se transmit dintr-o iterație în următoarea. Niciun tool nu recunoaște din cuvinte că e vorba despre planificare.

O posibilă formă a întregului calcul, presupunând durate pozitive, lucrări disponibile de la început, resurse identice și fără alte restricții de calendar

```text
stare = (timp, terminate, înLucruCuOreRămase)
dacă totul este terminat, întoarce timpul și planul
pentru fiecare submulțime fezabilă de lucrări care pot începe
    pornește lucrările alese
    dacă nu rulează nimic, această alternativă nu poate avansa
    avansează până la prima terminare și actualizează toate lucrările
    rezolvă recursiv din noua stare
întoarce cel mai bun plan fezabil sau imposibil dacă nu există niciunul
```

O submulțime poate lăsa resurse libere. Poate fi chiar vidă când există lucrări în curs. Păstrăm alternativele cu același timp final dacă se cer toate soluțiile. Numărul stărilor poate crește foarte mult. Dacă execuția a fost întreruptă, un plan găsit rămâne doar o soluție posibilă până la demonstrarea optimalității.

**Acest algoritm este exemplul de tradus.** Un compilator nu deduce automat această formulare din orice soluție echivalentă. Dacă programul sursă folosește un optimizator extern, avem nevoie de semantica operațiilor sale sau marcăm traseul ca indisponibil.

### 8.3 Cum extragem circuitele pentru `proceduralMemory`

Comparăm soluții de antrenare din probleme diferite. În exemplu avem o căutare între stări. Într-o altă problemă poate apărea aceeași structură de căutare, cu alte reguli de trecere între stări.

1. Normalizăm numele locale și păstrăm ordinea operanzilor, legăturile și efectele. Indexăm fragmentele după structură pentru a evita comparațiile între toate perechile de programe.
2. Căutăm mai întâi potriviri cu structura și comportamentul procedurilor deja învățate. Păstrăm graful original și descompunerile alternative verificate, inclusiv când unele fragmente se suprapun. Comparăm fragmentele rămase și combinațiile de apeluri care se repetă. Păstrăm structura comună și transformăm diferențele compatibile în parametri. Dacă diferența este un calcul complet, parametrul poate fi el însuși o funcție. Dacă aceeași valoare apare în două locuri legate, păstrăm dependența.
3. Un rezultat posibil este `cautăMinim(stareInițială, scop, alternative, tranziție, cost)`. Regula care verifică disponibilitatea oamenilor aparține exemplului de planificare. Căutarea poate fi reutilizată în alte domenii dacă sunt respectate condițiile ei de aplicare.
4. Înlocuim fragmentele din programele inițiale cu apeluri ale funcției candidate. Păstrăm o abstracție dacă reduce descrierea întregii colecții, inclusiv definiția și argumentele, dacă păstrează comportamentul și dacă poate fi folosită pe alte probleme. La compunere urmărim ce condiții ale apelurilor interne au fost deja satisfăcute pe fiecare ramură și ce trebuie cerut încă apelantului. O condiție nedemonstrată rămâne explicită. Verificăm separat dacă modelului îi este mai ușor să o aleagă. O bibliotecă mare cu funcții aproape identice poate înrăutăți alegerea. Verificăm dacă delimitările propuse corespund și subproblemelor întâlnite în cereri. Frecvența în cod nu stabilește singură ce merită învățat.

Derivăm biblioteca doar din antrenare. Când generăm etichete pentru o familie, verificăm și cazul în care biblioteca a fost construită fără acea familie. Altfel am putea învăța doar să recuperăm o soluție pe care tocmai am pus-o acolo.

### 8.4 Cum învață legătura dintre sens și circuit

Aici e nevoie de învățare. Codul poate arăta o condiție asupra numărului de oameni. Nu indică automat ce cuvinte au introdus condiția, dacă provine din cererea curentă sau dacă a fost stabilită anterior.

1. La antrenare, compilatorul cunoaște graful soluției. Îl acoperă cu apeluri de bibliotecă și subcircuite locale. Pot exista mai multe descompuneri corecte. Căutarea lucrează dinspre rezultat spre intrări, păstrează alternativele și refolosește calculele comune.
2. Separat, vsaLLM primește numai enunțul și starea permisă. `Reading` generează firele sintactice. `Retrieval` și `Deduction` oferă candidați cu proveniență. În exemplu apar mai multe valori identice cu roluri diferite. „Doi oameni în echipă”, „două ore pentru A” și „doi oameni pentru C” trebuie să rămână trei referințe distincte.
3. Pentru fiecare intrare a planului de referință căutăm ce surse vizibile ar putea s-o furnizeze. Excludem incompatibilități demonstrate prin tip, unitate, identitate și domeniul variabilei. Dacă două surse rămân posibile, folosim dependențele din restul programului, alte probleme și variații controlate. De pildă, schimbăm numai capacitatea echipei în date structurate, menținând cerința lui C. Urmărim **ce tranziții devin permise**, chiar dacă timpul final rămâne același. Dacă nu putem actualiza coerent și intrarea vizibilă, folosim variația doar pentru verificarea programului.
4. Învățăm mai întâi din legăturile determinate. Când există mai multe trasee verificate, antrenarea poate recompensa probabilitatea totală pe acele trasee. Dacă nu știm care fragment justifică o alegere, lăsăm acea etichetă nedeterminată. Dacă funcția lipsește din memoria vizibilă, consemnăm lipsa sau verificăm o construcție din elemente disponibile. Niciun răspuns nu se introduce din cod în intrarea modelului.
5. Executăm fiecare pas ales pentru antrenare cu uneltele reale. Numai rezultatul produs devine disponibil la pasul următor. La evaluare retragem soluția de referință. Înregistrăm separat deducțiile selectate, delegarea și rezolvarea efectivă.

**Ce primește modelul la întrebarea despre B?** Din `history` recuperează problema și rularea anterioară. Din `sessionState` recuperează datele confirmate. Noua replică furnizează o activitate începută cu timp rămas. În `workingMemory` sunt disponibile versiunea inițială și modificarea propusă. Modelul poate reutiliza circuitul schimbând starea inițială. Stările explorate în interiorul căutării aparțin unei singure execuții. Ele nu devin fapte ale conversației.

**Limita.** Dacă mii de exemple folosesc mereu două persoane și două ore, niciun algoritm nu poate deduce numai din coincidența valorilor care dintre ele justifică fiecare argument. Avem nevoie de date care despart aceste roluri sau de o sursă explicită. Volumul util este numărul de diferențe de sens pe care exemplele ne permit să le învățăm.

### 8.5 Ce etichetă punem la o decizie

Într-o stare concretă, căutăm offline continuări care construiesc o parte necesară dintr-o soluție verificată. Putem începe cu regula de precedență sau cu cea de capacitate. Ambele pot fi corecte. Căutarea urmărește legăturile dintre rezultate, nu enumeră toate conversațiile posibile.

- **Continuare verificată.** Pasul contribuie la o soluție completă, respectă efectele cerute și rezistă la intrări care diferențiază interpretările. Îl putem folosi ca țintă împreună cu celelalte alternative demonstrate.
- **Contraexemplu.** Un calcul încalcă o condiție, o scriere modifică ceva nepermis sau o legătură e incompatibilă. Nu recompensăm o greșeală urmată de anularea ei. Putem învăța separat repararea pornind din starea greșită.
- **Nedeterminat.** Dacă am oprit căutarea sau ne lipsește o dovadă, nu tratăm pasul ca greșit. Un eșec al căutării interne nu dovedește că utilizatorul a omis o informație.

Pentru scară mare folosim întâi legăturile certe și reutilizăm descompunerile pentru structuri repetate. Rezervăm căutarea mai scumpă pentru ambiguități și, după prima antrenare, pentru stările greșite în care ajunge efectiv modelul. Nu trebuie să simulăm de la zero fiecare permutare pentru fiecare problemă.

**Controlul cel mai util.** Schimbăm soluția de referință cu altă implementare corectă păstrând cererea și pașii anteriori. Firele primite de rețea trebuie să rămână identice. Apoi păstrăm aceleași numere și schimbăm o condiție din cerere, de exemplu „B poate aștepta” în „B este deja în lucru”. Aici alegerea modelului și rezultatul trebuie să se schimbe.
