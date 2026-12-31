# vsaLLM · 31 decembrie 2026

## Ce avem acum

În [ramura curată](https://github.com/ml-circuits-research/vsaLLM/tree/learned-only) păstrăm numai politicile învățate, operațiile elementare, inducția, datele pentru excludere din antrenare și verificările. Am păstrat separat copia Git completă la `d92b5f4`. Nicio arhivă din vechiul sistem nu este acceptată de încărcător. V6c rămâne pe pagina publică. Datele de mai jos provin din experimente locale.

Numele sistemului este vsaLLM. Pentru componenta de dialog propun numele **dialogueVSA**. Numele în manifestele existente este încă `vsaLLM`. Cele trei responsabilități au șapte seturi de ponderi învățate separat. Patru aleg acțiunile și argumentele conversației, actualizările, informația amintită și răspunsul. Unul alege deducții. Două aleg calcule aritmetice și programe pe colecții. Cititorul sintactic al soplang-nlu este un model preantrenat separat.

O decizie folosește perechi între rol și valoare. Fiecare pereche activează câte o poziție cu semn în patru blocuri de câte 65.536 de poziții. Modelul compară vectorii acțiunilor permise prin produs scalar normalizat cu ponderile învățate. Îmbinarea și alegerea sunt învățate în cadrul meniului. Meniul, tipurile și programul care execută operațiile sunt scrise de noi. Nu avem încă generarea liberă a unui circuit din firele întregii conversații.

## Ce s-a schimbat la curățenie

| 605 conversații cunoscute, același evaluator | Corecte | Greșite | Abțineri | Goale |
|---|---:|---:|---:|---:|
| R32, mesaje întregi | 100 | 210 | 247 | 48 |
| R33, pe segmente | 111 | 201 | 244 | 49 |
| R34, mesaje întregi | 96 | 187 | 274 | 48 |
| R34, pe segmente | 108 | 176 | 279 | 42 |
| R34, aceleași segmente, limitele grupurilor fără roluri | 102 | 153 | 302 | 48 |
| R34, aceleași segmente, cuvinte și punctuație | 83 | 161 | 313 | 48 |
| V6c pe pagina publică | 202 | 89 | 314 | 0 |
| Qwen3 1.7B, cu raționament activat | 357 | 230 | 0 | 18 |

Proba de sintaxă păstrează ponderile, cititorul și ordinea mesajelor. Ascundem grupurile sau etichetele după citire. Adăugarea etichetelor a câștigat 30 de conversații și a pierdut 24. Ascunderea informației la evaluare nu simulează o reantrenare fără ea. Pe grafuri, cu 55 de cazuri, obținem 11, 17 și 23 în ordinea cantității de informație despre sintaxă.

R34 a câștigat 9 conversații și a pierdut 12 față de R33 pe segmente. A dat cu 25 de răspunsuri greșite mai puțin. Acoperirea a scăzut. Dintre cele 108 corecte, 89 sunt răspunsuri unice, 16 sunt refuzuri punctate drept corecte și 3 conțin răspunsuri multiple. Setul de dezvoltare este cunoscut. Ultima replică decide scorul. Rezultatele specialistului cu faptele furnizate direct nu măsoară conversația.

Datele brute, condițiile și amprentele fiecărei rulări se află [în nlu-demo](https://github.com/ml-circuits-research/nlu-demo/tree/f544f512/benchmarks/webmeet/results/vsallm-dev). Folosim `vsallm-r34.json`, `vsallm-r34-reading.json` și predicțiile asociate. Cazurile rămân în dosarul separat de evaluare. R34 a fost antrenat la `4c965ae`. Modificarea ulterioară a învățării câmpurilor din catalog a recuperat aceleași nouă corespondențe pe 786 de exemple cu câmp, dar nu face parte din antrenarea R34.

## Date și proceduri

Folosim [loturile versionate](https://github.com/ml-circuits-research/sop-llm-dataset/tree/85a11474/datasets/common/simulation/batches/vsaLLM). Cele 15.405 rânduri sursă includ 60.685 de intervenții ale utilizatorului. Există 13.347 de identificatori de grup diferiți. Nu rezultă că sunt 13.347 de probleme sau formulări independente.

| Responsabilitate | Rânduri sursă | Ce măsoară |
|---|---:|---|
| Conversație | 6.487 | 5.039 pentru alegerea acțiunilor și 1.448 pentru antrenarea răspunsului. Se adaugă 939 variante segmentate din enunțurile existente. |
| Actualizări din conversație | 7.089 | Exemple pentru localizarea și alegerea câmpurilor din sesiune. |
| Deducție | 1.895 | 934 de decizii pozitive și 23.305 respingeri de legături nevalide. |
| Rezolvare | 3.913 | 2.887 enunțuri aritmetice și 1.026 cazuri de grafuri. |

Se suprapun 3.979 de rânduri între dialog și specialiști. Cele 3.264 de variante suplimentare pe 816 probleme de grafuri sunt doar material de control în R34. Nu adunăm deciziile, epocile, variantele și rândurile.

Sunt active 45 de deducții, 4 operații aritmetice refolosite prin compunere și 5 programe pe colecții. Două perechi de programe sunt soluții simetrice. În R34 pe segmente au fost folosite efectiv 6, 4 și respectiv 3 proceduri. Nu ștergem restul pe baza unui singur test.

O rulare CPU a măsurat 7,08 ms pentru extragerea subexpresiilor aritmetice, 9,02 ms pentru deducții și 98,42 ms pentru căutarea programelor pe colecții. Citirea enunțurilor aritmetice și etichetarea deciziilor au durat 29,84 secunde. Generarea și verificarea celor 3.984 de variante controlate a durat 697 ms. Inițializarea de 2,74 secunde și ajustarea ponderilor sunt separate. Comanda este `node training/quality/time-induction.mjs`, pworker `job-0b40a11ce36a`. Nu extrapolăm la biblioteci de altă dimensiune.

## Următoarea schimbare de arhitectură

1. **Ce poate exprima modelul.** Acum o cerere despre relații poate cere un verdict, iar o procedură pe colecții întoarce un număr sau o observație logică. Nu avem încă o cerere generală care să indice ce variabilă trebuie returnată dintr-o relație. Nicio cantitate de exemple nu poate compensa lipsa tipului de ieșire. Propun să reprezentăm explicit rolurile cunoscute, rolurile de găsit și sursele lor. Politica trebuie să aleagă rolurile, inclusiv cazurile cu mai multe soluții.
2. **Ce poate lega.** Unificăm referințele la informații, cantități și relații prin origine, tur, versiune și domeniu. Un rezultat intermediar trebuie să poată deveni argumentul oricărui circuit compatibil. Pornim de la ce pot exprima firele deja definite. Verificăm separat dacă argumentul dorit apare între candidați și dacă modelul îl selectează.
3. **Ce vede când alege.** Prima acțiune vede puține informații despre starea curentă. Citirea pe segmente ajută, dar tratează temporar fiecare segment ca o replică întreagă. Păstrăm un singur tur cu mai multe referințe la segmente și decizii învățate despre ce înregistrează și la ce răspunde. Nu păstrăm automat ultimul răspuns. Nu transformăm o lipsă de dovezi într-o negație.
4. **Ce învață efectiv.** Măsurăm câte cazuri pot fi reprezentate, câte oferă toate referințele, câte au selecția corectă și câte dau răspunsul final. Extindem datele pe tipuri de legături lipsă, cu aceeași exprimare pentru rezultate diferite și aceeași procedură pentru exprimări diferite. Un exemplu rămâne la sursă. Refolosim doar artefacte verificabile. La schimbarea sensului unei operații, refacem învățarea dependentă și păstrăm celelalte componente.

Nu am atins reperul V6c sau Qwen. Nu recomand publicarea acestui model.
