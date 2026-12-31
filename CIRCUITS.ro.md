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
regulaValorii(minimComenzi, prag) =
    client ↦ client.comenzi >= minimComenzi ȘI client.cheltuieli > prag

regulaSelecției(țară, minimComenzi, prag) =
    client ↦ client.țară = țară ȘI regulaValorii(minimComenzi, prag)(client)

raport(clienți, țară, minimComenzi, prag) =
    numărăDacă(clienți, regulaSelecției(țară, minimComenzi, prag))
```

Semnul `↦` introduce funcția care verifică un singur client. `regulaValorii` este definiția generală. `regulaValorii(3, 1000 €)` produce o funcție configurată pentru aceste două valori. `numărăDacă` furnizează pe rând clienții funcției de selecție.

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

Propun patru acțiuni și o declarație explicită pentru fiecare parametru al unei funcții noi. Acestea sunt semnificațiile acțiunilor, încă nu o schemă definitivă.

| Acțiune | Ce alege vsaLLM | Ce întoarce executorul |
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

De exemplu, o funcție generală `comparăDupă` primește o proprietate, o comparație și un reper. Întoarce o funcție care verifică un obiect. `ambele` primește două asemenea funcții și întoarce o funcție care cere ca ambele verificări să reușească. Acestea se pot defini o dată ca circuite de uz general.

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

Pentru a localiza dificultatea putem furniza, numai la diagnostic, pe rând subscopurile corecte, circuitul corect sau legăturile corecte. Dacă rezolvarea reușește imediat ce primește subscopurile, atunci problema este descompunerea cererii. Un constructor separat ar trata altă problemă. Rezultatele cu ajutor nu se raportează ca reușite ale modelului.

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
| `Retrieval` caută în `knowledgeBase`, `sessionState` și `history`. `Deduction` poate pregăti conversia. | Păstrăm exact ce a ajuns în `workingMemory`, inclusiv alternativele. Codul de referință rămâne în afara acestei memorii. |
| Construim eticheta pentru `Decision`. | Dacă există conversia în minute, o putem folosi. Dacă există numai relația dintre unități, putem construi conversia folosind-o. Dacă nu avem o sursă vizibilă pentru 60, marcăm lipsa. |
| `Execution` execută apelul de referință în mediul de antrenare. | Următoarea decizie poate indica rezultatul real de 120 de minute. Scăderea folosește 120 ca primul argument și 95 ca al doilea. |
| Verificăm rezultatul și aplicăm `Update`. | Rezultatul trebuie să fie 25 de minute. O operație de calcul nu autorizează salvarea vreunei preferințe personale. |

Dacă rețeaua primește deja o concluzie justificată de 25 de minute, putem verifica și traseul scurt prin care selectează acea concluzie. Nu forțăm refacerea inutilă a tuturor operațiilor din cod.

### Cum generăm multe situații utile din același program

- **Definire.** Dacă problema cere o funcție pentru argumente viitoare, păstrăm parametrii liberi. Nu inventăm valori concrete din exemplele ascunse.
- **Compunere.** Identificăm subcircuite care se repetă în soluții diferite din antrenare. Când o parte sigură și verificată există deja în biblioteca comună, putem învăța alegerea ei. Când lipsește, putem învăța construcția din părți. Verificăm de fiecare dată soluția recompusă.
- **Alegerea argumentelor.** Păstrăm variante în care două valori au același tip. Verificăm dacă inversarea ordinii sau schimbarea unei singure intrări modifică rezultatul cum trebuie.
- **Reluare.** Dacă avem două cereri succesive și soluțiile lor, comparăm circuitele pentru a afla ce a rămas identic. Al doilea pas primește istoricul și rezultatele produse efectiv de primul. O problemă izolată nu dovedește cum s-ar fi desfășurat o conversație.
- **Corectare.** O execuție eșuată poate da un exemplu de reparare numai dacă eroarea este vizibilă și varianta corectată trece verificări noi. Marcăm separat greșelile introduse artificial.

**Nu toate perechile text–cod au aceeași valoare.** Un comentariu și o funcție pot ajuta la căutare. Un program cu teste poate ajuta la verificarea unui circuit. Un dialog cu interogări executabile ajută la istoric și schimbarea cererii. Dintr-o singură funcție nu putem deduce că vizitatorul a acceptat o propunere, a cerut o explicație sau a autorizat memorarea.

În lotul vechi erau 877 de probleme originale MBPP și APPS între cele 2.619 construcții. Celelalte erau reformulări, exerciții auxiliare și exemple sintetice. Pentru noul lot vom raporta separat problemele originale, soluțiile, structurile de circuit distincte, cazurile verificate, conversațiile și deciziile de antrenare. [Surse candidate, cifre, riscuri și traseul tehnic](CIRCUITS.md#8-automatic-training-data-from-existing-programs). Nu am importat date noi.
