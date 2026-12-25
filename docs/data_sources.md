# Data sources

The source register: who publishes each file under `data/raw/`, what it holds, its coverage, its
known coding breaks and the terms on which it may be reused. Paths are relative to `data/raw/`,
where files are grouped by publisher (`dgt/`, `ine/`, `transportes/`, `cores/`, `catalonia/`,
`barcelona/2025/`, `emef/`, `crtm/`, `idescat/`). `data/raw/manifest.csv` lists every file with
size, SHA-256, source URL, description, the date added and, for a file filed under a new name whose
URL does not end in its original name (a member of a zip archive, a portal's download link, a
browser's generic name), the name it was downloaded as. Only files the code reads, or a published
document a check compares against, are kept. What each dataset may be joined to is in
[`DATA_CONTRACT.md`](DATA_CONTRACT.md).

The DGT, INE, Ministerio de Transportes and CORES files are the national context: trends,
denominators, exposure, rates and aggregate comparisons. The EMEF and EDM2018 travel surveys
supply car-driving kilometres by driver age. The Servei Català de Trànsit file is the Catalan
crash microdata and the Guàrdia Urbana tables are the Barcelona microdata. No record is linked
across sources and there is no merged database.

## Providers

- **DGT en Cifras** (Dirección General de Tráfico,
  <https://www.dgt.es/menusecundario/dgt-en-cifras/>): yearly definitive injury-crash statistics,
  the historical series, the crash microdata, the driver census, the kilometre estimates and the
  speed-factor report. Provisional and definitive series, and 24-hour and 30-day death counts, are
  never mixed.
- **INE** (Instituto Nacional de Estadística): resident population by province, age and sex.
- **Ministerio de Transportes y Movilidad Sostenible**: MOVILIA 2006 and 2007 travel surveys;
  monthly traffic on the state toll-motorway network from 1990 (Boletín Estadístico Online);
  annual vehicle-kilometres and the share of heavy vehicles by type of road on the State, regional
  and provincial interurban networks, 2004-2025: table 1.2.14 of the yearbook *Los transportes y
  las infraestructuras 2025*, whose road-traffic tables (1.2.13 to 1.2.17) the Dirección General
  de Carreteras publishes as a "Serie histórica" on its page *Evolución del tráfico*
  (<https://www.transportes.gob.es/carreteras/nuestra-red/movilidad/evolucion-trafico-desde-2000>).
  The file the study kept until December 2026 (`transportes/anuario_carreteras_2023.pdf`, from
  `carreteras_2023.pdf`) was the 2023 edition of the same series, not the roads chapter of the
  Anuario Estadístico 2023 as the register then said: the Anuario Estadístico's roads chapter
  holds road lengths, and it carries the same vehicle-kilometres in its traffic chapter (chapter
  8, table 7.1).
- **CORES** (Corporación de Reservas Estratégicas de Productos Petrolíferos, which keeps Spain's
  compulsory oil stocks and publishes the official petroleum statistics under Ley 34/1998):
  monthly consumption of petroleum products from 1996.
- **Servei Català de Trànsit** (Departament d'Interior i Seguretat Pública, Generalitat de
  Catalunya): an export of the crashes in Catalonia with at least one death or serious injury,
  2010-2023, downloaded as `export.csv` from the Generalitat's open-data portal, dataset
  `rmgc-ncpb`, "Accidents de trànsit amb morts o ferits greus a Catalunya"
  (<https://analisi.transparenciacatalunya.cat/d/rmgc-ncpb>). The URL was not kept at download;
  on 8 October 2026 the file's row count and its yearly totals of deaths and serious injuries
  equalled the portal's, whose rows were last updated on 5 December 2024. On 17 December 2026 the
  portal's dataset still ended in 2023 (24,478 rows, the same date of last update), so no open
  record file covers 2024 or 2025 and the Catalan analyses stay at 2010-2023. The Servei Català de
  Trànsit's yearly report has a 2025 edition with the year's Catalan totals: Servei Català de
  Trànsit, *Anuari estadístic d'accidents de trànsit a Catalunya 2025*, 10 December 2026:
  <https://hdl.handle.net/20.500.14007/6850>. It is context only and is not archived: its PDF
  reserves all rights ("Tots els drets reservats"), although the record of it in the
  Generalitat's repository names CC BY-NC 4.0, so it is neither redistributed under `data/raw/`
  nor used for a check, and it supplies no number to the study.
- **Ajuntament de Barcelona** (the crashes are recorded by the Guàrdia Urbana, the city police):
  six tables of the crashes the Guàrdia Urbana attended in Barcelona in 2025, with the people,
  vehicle records, crash types and recorded causes, downloaded as `download.csv` to
  `download(5).csv` from Open Data BCN, datasets `accidents-gu-bcn`, `accidents-persones-gu-bcn`,
  `accidents-vehicles-gu-bcn`, `accidents-causes-gu-bcn`, `accidents_causa_conductor_gu_bcn` and
  `accidents-tipus-gu-bcn`
  (<https://opendata-ajuntament.barcelona.cat/data/ca/dataset/accidents-gu-bcn>
  and its sibling pages). The URLs were not kept at download; on 8 October 2026 each file's size
  equalled that of the portal's 2025 resource (last modified 17 February 2026), whose download URL
  the manifest now gives. The portal's download route answered with a bot check, so the checksums
  could not be compared.
- **ATM, Idescat and Institut Metròpoli** (Enquesta de mobilitat en dia feiner, EMEF; published by
  the Autoritat del Transport Metropolità on the Observatori de la Mobilitat de Catalunya,
  <https://www.omc.cat/ca/w/enquesta-emef>): public-use microdata of the working-day mobility
  survey, 2014-2025, one trip file, one respondent file and one dictionary per year
  (`emef/<year>/`), with the 2025 executive summary (`emef/2025/`) and the technical document of May
  2026 (`emef/docs/`). Each file of 2014-2024 was compared byte for byte with the copy served by
  omc.cat on 7 October 2026 and matched; each 2025 file and document, with a second download from
  omc.cat on 17 December 2026, and matched. The same page links the survey's report on distances and
  speeds in 2021, from which the ratio of road to straight-line distance is typed. Its reuse rights
  are unresolved, so it is not kept here: its figures are the one exception to rule 1 of the [data
  contract](DATA_CONTRACT.md), which gives the report's title, producer, date, address, SHA-256 and
  pages.
- **Àrea Metropolitana de Barcelona** (RECAM, <https://recam.amb.cat>): the EMEF 2024 executive
  summary by Institut Metròpoli (`emef/2024/`), against which the processing of the microdata, the
  2019-2024 universes and the 2024 sample are checked. It gives four of the published distances the
  distance model is checked against; the others are the 2021 report's.
- **Idescat** (Institut d'Estadística de Catalunya, <https://www.idescat.cat>): the release on the
  2024 census and economic activity (`idescat/`), the source of the count of employed people aged
  65 and over in Catalonia.
- **CRTM** (Consorcio Regional de Transportes de Madrid): the Encuesta Domiciliaria de Movilidad
  2018 (EDM2018), public microdata on the CRTM's ArcGIS open-data site.

## Reuse terms

The code in this repository is under the MIT licence (`LICENSE`), which covers the code only. The
files under `data/raw/` are not under it: each keeps the terms of the body that published it. Nor
are the results computed from them, the result tables, the figures and the tools' data: each may be
reused on the terms of the sources it is computed from, and the site's downloads page
(`site/downloads.html`, built from `src/dgt_stats/dictionary.py`) names those sources for every
published table and gives their conditions. The published terms of most sources below allow their
data to be transformed and the results published and reused, commercially or not, on conditions. The
exceptions are these:

- DGT's statistics other than the crash microdata carry no licence. They are reused as public-sector
  information under Ley 37/2007, and this project applies to them the datos.gob.es conditions.
- CORES's legal notice allows its information to be used, on conditions, but not reproduced without
  its written authorisation. This project does not have that authorisation for the file kept here.
- The legal notice of the Observatori de la Mobilitat de Catalunya (OMC) restricts its contents in
  one section and opens them to reuse in another. This project relies on the second for the EMEF
  microdata and dictionaries. Whether three documents on the survey published there may be reused is
  an open question, and this project has no permission for them.
- The AMB's executive summary of the EMEF 2024 is under a licence that allows neither derived works
  nor commercial use (CC BY-NC-ND 4.0). It is kept unchanged, no table reproduces it, and this
  project takes from it only published figures against which the processing of the survey, its
  universes, its 2024 sample and the distance model are checked.

The table gives each provider's terms, and the section after it quotes the CORES and OMC notices.
The CORES, OMC and Generalitat notices are given as read on 22 December 2026, and the others as read
on 19 September 2026 or on the date in the table. On 17 December 2026 the datos.gob.es, DGT, INE,
Idescat and CRTM notices and the licence of each of the six Open Data BCN datasets still read as
summarised here; the Ministerio de Transportes' site answered every request with "page not found",
so its notice could not be read again. Whatever the provider, this project names the source, keeps
every file as downloaded with its checksum and date added (the `added` column of the manifest), its
edition or reference year and, where the provider's record gives one, the publisher's date of last
update (the description), publishes aggregates only, and claims no endorsement from anyone. Some
files are not downloads: `ine/ine_poblacion_provincias_edad_sexo.csv` and
`ine/ine_poblacion_edad_simple_sexo.csv` are extracts of INE tables 56947 and 56934 written by
`scripts/fetch_ine.py` (nationality total where relevant and the 1 January and 1 July periods,
columns renamed), and the files under `crtm/edm2018/` are extracts of the CRTM's EDM2018 workbooks
written by `scripts/fetch_edm.py` (columns and, for trips, car-driver rows kept as published; the
manifest gives each workbook's checksum).

| Provider | Files | Terms as published | Notice |
|---|---|---|---|
| DGT, catalogued on datos.gob.es | crash microdata and dictionary (`dgt/microdata/`) | free, non-exclusive licence for commercial and non-commercial reuse: name the origin of the data, do not distort its meaning, keep the date of last update, do not suggest that the publisher endorses the reuse, keep the metadata | <https://datos.gob.es/avisolegal>, the licence named in the catalogue record of the 2024 microdata (<https://datos.gob.es/catalogo/e00130502-ficheros-de-microdatos-de-accidentes-con-victimas-2024>, not archived here) |
| DGT, from dgt.es | series, statistical tables, driver census, kilometre estimates and the speed-factor report (`dgt/tables/`, `dgt/census/`, `dgt/km_itv_2022/`, `dgt/km_itv_2024/`, `dgt/km_itv_2025/`, `dgt/reports/`) | public-sector information within the scope of Ley 37/2007. DGT's legal notice claims the intellectual property of the portal, its graphic design and its code, states that unauthorised reproduction, distribution, commercialisation or transformation of those works other than for personal and private use is an infringement, and warns that unauthorised placement of the information the portal contains may lead to legal action; it grants no reuse licence for the statistics and names no licence at all. Redistribution of these files here therefore rests on the Ley 37/2007 regime for public-sector information, applying the datos.gob.es conditions above to every DGT file by this project's own choice; no permission has been requested from DGT | <https://www.dgt.es/contenido/aviso-legal/> |
| INE | population (`ine/ine_poblacion_provincias_edad_sexo.csv`, `ine/ine_poblacion_edad_simple_sexo.csv`) | [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) unless a product says otherwise; processed data are cited as "Elaboración propia con datos extraídos del sitio web del INE: www.ine.es"; keep the date of last update; do not suggest that INE endorses the reuse | <https://www.ine.es/aviso_legal/> |
| Ministerio de Transportes y Movilidad Sostenible | MOVILIA 2006 and 2007 workbooks (`transportes/movilia_2006.xls`, `transportes/movilia_2007.xls`); the toll-motorway traffic series (`transportes/peaje_trafico_total.xls`); the road-traffic series of the yearbook *Los transportes y las infraestructuras 2025* (`transportes/carreteras_2025.pdf`) | reusable for commercial and non-commercial purposes: cite "Origen de los datos: Ministerio de Transportes y Movilidad Sostenible", keep the date of last update, do not distort the content, do not suggest endorsement, keep the metadata | <https://www.transportes.gob.es/ministerio/aviso-legal> |
| ATM (Autoritat del Transport Metropolità), on omc.cat | the EMEF microdata and dictionaries in `emef/`, the 2025 executive summary (`emef/2025/emef_2025_executive_summary.pdf`), the technical document of May 2026 (`emef/docs/emef_technical_document_2025.pdf`) and the methodology report 2003-2018 (`emef/docs/emef_methodology_2003_2018.pdf`, by the IERMB, now Institut Metròpoli), all kept unchanged | for the microdata and dictionaries, the OMC legal notice's open-data clause, which permits reproduction, distribution, public communication and transformation worldwide and without time limit under article 8 of Ley 37/2007 unless a work's own licence or notice says otherwise, on four conditions: cite the rights holder (Consorci de l'Autoritat del Transport Metropolità de l'àrea de Barcelona), do not distort the meaning, cite the source, state the date of last update (the manifest descriptions give each file's date on omc.cat). Another section of the notice restricts the website's contents, and the documents are an open question (both below). The dictionaries' own notes add that results computed from the public-use files are the user's responsibility, not official statistics, and should be cited as "ATM, Idescat i Institut Metròpoli, <year>. Enquesta de mobilitat en dia feiner <year>. Autoritat del Transport Metropolità"; they also allow an estimate to be published only if it rests on at least 20 sample observations, and a table only if at least 60% of its cells can be, and require a cell that may not be published to be marked ".." (note 3 of the `Sumari` sheet). Every published table built from the survey meets the first two conditions (`src/dgt_stats/emef/publication.py`, also applied to the age mix of `risk_coverage` in `src/dgt_stats/exposure_risk/coverage.py`). The files depart from the third: a cell the rule withholds is left empty, so that its column stays numeric, with the count of sample observations it would rest on beside it | <https://www.omc.cat/ca/avis-legal>, read on 7 October 2026 and again on 22 December 2026; the `Sumari` sheet of each dictionary |
| Consorcio Regional de Transportes de Madrid (CRTM), on its ArcGIS open-data site | the EDM2018 extracts in `crtm/edm2018/` | the CRTM open-data licence permits reuse, commercial or not, on conditions: cite the CRTM as the source, saying whether the data are raw or processed (*datos en bruto o explotados*); show "Powered by CRTM" with a link to www.crtm.es on any digital platform that uses the data; keep, unaltered, the metadata on the date of update and the conditions of reuse; keep the information shown up to date; do not manipulate or distort the information, do not use it to harm the public image of the CRTM or of public transport, or where it could be linked to illegal acts, and do not suggest that the CRTM takes part in, sponsors or supports the reuse. The CRTM's own data are shared under the same type of licence, so the extracts, which keep columns and rows of the published workbooks unchanged, are distributed under it; derived works that add value may be offered under different licences, and the tables computed from the extracts are such works. The site cites the Madrid figures as processed data, Powered by CRTM | <https://www.crtm.es/licencia-de-uso>, the licence linked from each ArcGIS item, read on 8 October 2026 and again on 17 December 2026 |
| Idescat (Institut d'Estadística de Catalunya) | `idescat/idescat_census_2024_activity_release.html`, the release of 8 July 2026 on the 2024 census and economic activity, kept unchanged; one count from it (67,143 employed people aged 65 and over in Catalonia) is typed into `emef/exposure.py` | Idescat's legal notice, section "Intellectual property rights", allows the information on its website to be reused provided that the source is quoted, the content is not altered or denatured and the date of the latest update is mentioned; information processed afterwards is cited as "Source: created upon the basis of Idescat's own data" (unprocessed, "Source: Idescat"); no involvement, sponsorship or support by Idescat may be suggested; Idescat may limit reuse to protect other legal interests, such as privacy or third parties' intellectual property. It names no Creative Commons or other standard licence, and cites Ley 37/2007 as amended by Ley 18/2015 | <https://www.idescat.cat/institut/web/?lang=en> (legal notice), read on 8 October 2026 |
| Àrea Metropolitana de Barcelona (AMB), on its repository RECAM (recam.amb.cat) | `emef/2024/emef_2024_executive_summary.pdf`, *Enquesta de mobilitat en dia feiner: EMEF, 2024* (Institut Metròpoli, edited by the AMB, issued 1 April 2025; <https://hdl.handle.net/20.500.14439/4922>), kept unchanged; four figures from it (the mean straight-line trip and the daily straight-line kilometres per person in three age groups) are typed into `emef/distance.py`, where they are used only to check the distance model, and further published figures into `emef/ingest.py`, where they are used only to check the processing of the microdata | Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0), rights holder the Àrea Metropolitana de Barcelona, as the repository's record of the item states: the PDF may be copied and redistributed unchanged, for non-commercial purposes, with attribution and a link to the licence. The MIT licence of the code does not reach it, and a commercial reuse of the PDF goes back to the AMB | <https://creativecommons.org/licenses/by-nc-nd/4.0/>, the licence named in the item's record (`dc.rights`, `dc.rights.uri`, `dc.rights.holder`), read through the repository's API on 8 October 2026 |
| CORES | `cores/cores_consumos_pp.xlsx` | CORES allows its information to be used if its meaning is not distorted, whatever uses it ends with the words "Fuente CORES (www.cores.es)", the date of last update is given where the information refers to a date, and nothing suggests that CORES supports the user's conclusions. It prohibits reproducing the information without its prior written authorisation, which this project has not obtained for this file (below) | <https://www.cores.es/es/aviso-legal>, section 3, read on 22 December 2026 |
| Servei Català de Trànsit, on the Generalitat's open-data portal | `catalonia/accidents_morts_ferits_greus_catalunya_2010_2023.csv` | the portal gives the licence as "See Terms of Use", linking the Llicència oberta d'ús d'informació - Catalunya: sharing, modification and reuse are free on condition that the content and its meaning are not altered, the source is cited as "Generalitat de Catalunya. Departament d'Interior i Seguretat Pública. Servei Català de Trànsit", and the date of last update is stated (5 December 2024 on the portal); sublicensing is not allowed, so the file is redistributed here under that licence and not under the code's. Information supplied anonymised or pseudonymised must carry a prohibition on "activitats tendents a revertir el procés de dissociació mitjançant l'addició de noves dades obtingudes d'altres fonts". The file names and identifies no one, so this project applies the prohibition to it and to every table computed from it: no one may try to reverse the anonymisation by adding data from other sources | <https://web.gencat.cat/ca/generalitat/dades-indicadors/dades-obertes/llicencies>, where the address the portal gives (<https://administraciodigital.gencat.cat/ca/dades/dades-obertes/informacio-practica/llicencies/>) now leads, read on 8 October 2026 and again on 22 December 2026; dataset metadata at <https://analisi.transparenciacatalunya.cat/d/rmgc-ncpb> |
| Ajuntament de Barcelona (Guàrdia Urbana), on Open Data BCN | the six tables in `barcelona/2025/` | Creative Commons Attribution 4.0 for each of the six datasets: reuse, commercial or not, with attribution to the Ajuntament de Barcelona, a link to the licence and a note of any changes. The files are kept unchanged here; the analysis reads them into new tables, which the site describes | <https://creativecommons.org/licenses/by/4.0/>, the licence each dataset's metadata names, read on 8 October 2026 |

### The CORES and OMC notices

**CORES.** Section 3 of its legal notice prohibits reproducing the information on its website
without authorisation: "Queda prohibido reproducir, transmitir, modificar o suprimir la información,
contenido u advertencias de estas Webs sin la previa autorización escrita de CORES." It then allows
CORES's own information to be used ("CORES autoriza el uso únicamente de la información original de
CORES proporcionada a través de estas Webs"), on conditions that hold in every case:

- the meaning of the information is not distorted;
- CORES is cited as the source, whether the information is used word for word or by reference. In
  writing, the words "Fuente CORES (www.cores.es)" come at the end, "en lugar perfectamente visible
  y utilizando la misma calidad y tamaño tipográfico que la información donde se citan los datos
  obtenidos de CORES";
- where the information used refers to a given date, the date of its last update is cited;
- the use does not suggest that CORES supports, corroborates, confirms or sponsors the conclusions
  drawn from the information, or agrees with them.

On the site, those words and the date the file states end the caption of every figure drawn from the
data, the description of every table computed from them on the downloads page, and every page that
links such a table or prints a result that rests on the data. The copy of the file in
`data/raw/cores/` is a reproduction. It is redistributed here without the prior written
authorisation the notice requires, which this project has not obtained; the repository's owner may
ask CORES for it.

Fuente CORES (www.cores.es), last updated 14 September 2026.

**OMC.** The legal notice of the website on which the ATM publishes the EMEF has two sections on the
use of its contents, and does not say how they fit together.

- "Copyright i drets de propietat intel·lectual" restricts it. The contents are the ATM's exclusive
  property: "En queda prohibida la utilització sense permís previ de l'ATM. També en queda prohibida
  la reproducció, duplicació, còpia, venda, revenda o aprofitament amb finalitat comercial." And:
  "Es prohibeix la modificació, còpia, reproducció, descàrrega, transmissió, distribució o
  transformació dels continguts sense l'autorització del titular." Some contents may be downloaded,
  for private use and without commercial purpose. Contents that are not the ATM's own are there
  under a non-exclusive right of use: "La seva publicació per part de l'ATM no legitima l'ús per
  part de 3ers."
- "Dades Obertes" opens it: "L'Administració permet la reutilització dels continguts i de les dades
  per a tot el món i sense cap mena de limitació temporal ni restricció més enllà de les condicions
  bàsiques establertes en l'article 8 de la Llei 37/2007 [...] i sempre que no es contradigui amb la
  llicència o avís que pugui tenir una obra i que és la que preval." A work's own licence or notice
  therefore prevails over this clause.

This project relies on the open-data clause for the microdata, which the survey publishes as
public-use files ("Microdades d'ús públic"), and for their dictionaries. The dictionaries' notes, in
the table above, are those works' own notice, and prevail where they add to the clause.

The methodology report, the technical document and the 2025 executive summary carry no notice and
name no rights holder. The first is the work of the IERMB's team, now Institut Metròpoli. The other
two say that the ATM promotes the survey. The technical document says that Institut Metròpoli
carries it out; the summary credits Institut Opinòmetre with the fieldwork, and Institut Metròpoli
with its supervision, the coding and processing of the data and the analysis of the results (page
78). If Institut Metròpoli kept the rights, they are contents that are not the ATM's own, and their
publication on the website does not entitle others to use them. Whether they may be redistributed
here is therefore an open question. This project has obtained no permission for them, and the
repository's owner may ask the ATM. They are used only to check the processing of the survey, its
universes and samples, and for the dates of its 2025 fieldwork, and no table reproduces them.

### Dates of last update

The DGT (through datos.gob.es), INE, Ministerio de Transportes, CORES, OMC, Idescat, Generalitat and
CRTM terms require the date of the data's last update to be given or kept. The dates below are those
the providers publish, as the manifest's descriptions or the files themselves record them. Where a
provider publishes none, the date given is the download date (the manifest's `added` column), and
the entry says so. The methodology page's Reuse section gives the same dates, read from the manifest
or the file when the page is built.

- **DGT.** DGT en Cifras gives each file a page that states a date of creation and a date of last
  update. The manifest descriptions record the dates of last update of the latest files: the 2024
  crash microdata on 5 November 2025 (also on datos.gob.es), the 2025 microdata on 21 October
  2026, the 2025 series and statistical tables on 3 December 2026, and the 2025 kilometre release
  on 10 December 2026, its tables (`Material_Adicional2025.zip`, served unchanged since) being
  dated 2 December 2026. The pages, read on 17 December 2026, give dates for the earlier files too,
  which the manifest does not record: for the microdata of 2021, 30 September 2022; of 2022, 7
  February 2024; of 2023, 16 October 2024; for those of 2016-2019, 1 January of the data year, and
  for those of 2020, 1 January 2021, placeholders rather than dates of update; for the statistical
  tables of 2021, 30 September 2022; of 2022, 7 March 2024; of 2023, 30 October 2024; of 2024, 16
  April 2026; for those of 2020, 1 January 2020, a placeholder; and for the kilometre releases of
  2022, 24 November 2023, and of 2024, 19 May 2026. For DGT's other files (the driver census, the
  chapter workbooks of 2014-2019, the dictionary and the speed report) the register does not record
  the date DGT's pages give. The files without a recorded date are dated by download: from 18
  September 2026 or earlier (the manifest records the first files as added "before 2026-09-18") to
  22 September 2026, each file's date being in the manifest.
- **INE.** The population tables as downloaded carry no date of last update. The two extracts were
  written on 17 December 2026 from the tables as downloaded that day, which hold the reference
  dates to 1 January 2026; every cell to 1 January 2025 equals the extracts written from the
  tables downloaded on 19 September 2026 (table 56947) and 8 October 2026 (table 56934).
- **Ministerio de Transportes y Movilidad Sostenible.** No date of last update is published with
  the files. The road-traffic series of 2025 was created and last modified on 4 December 2026, by
  the PDF's own metadata (`tests/test_paths.py` checks the manifest against them), and the
  Dirección General de Carreteras' page calls its data definitive. The toll-motorway series was
  downloaded on 22 September 2026 and the MOVILIA workbooks on 19 September 2026, and are dated by
  download only.
- **CORES.** Every sheet of `cores/cores_consumos_pp.xlsx` states "Actualizado el 14-09-2026"
  (14 September 2026).
- **OMC (EMEF).** Each file's date on omc.cat is in its manifest description.
- **Idescat.** The census release is dated 8 July 2026.
- **AMB (EMEF 2024 executive summary).** Issued on 1 April 2025, as the repository's record
  states; its licence does not ask for a date of update.
- **Servei Català de Trànsit.** Rows last updated on the portal on 5 December 2024.
- **Ajuntament de Barcelona.** The 2025 resources were last modified on 17 February 2026.
- **CRTM.** The two EDM2018 workbooks were last updated on 27 February 2020, the modified date of
  their ArcGIS items. On 17 December 2026 the items still served the workbooks with the checksums
  the manifest gives, which also records the date. The extracts were written from them on 8 October
  2026.

## DGT crash microdata (`dgt/microdata/`)

| File | Coverage | Content |
|---|---|---|
| `accidentes_<year>.xlsx` | 2016-2025 | one row per injury crash: location, time, road, conditions, victims by severity and road-user type. 72 columns in 2016-2019, 74 in 2020 and 73 from 2021; two sheets each to 2024 (`ACCIDENTES_YY` and a description sheet), one sheet named `Sheet1` and no description sheet in 2025. Original names `Tabla-Accidentes-<year>.xlsx` (2016-2019), `TABLA_ACCIDENTES_<yy>.xlsx` (2020-2022), `TABLA_ACCIDENTES_<yy>.XLSX` (2023 and 2024) and `TABLA_ACCIDENTES_2025.XLSX` |
| `diccionario.xlsx` | all years | code lists for the coded fields (originally `Diccionario_Tabla_Accidentes.xlsx`) |

Source: Registro Nacional de Víctimas de Accidentes de Tráfico (Orden INT/2223/2014), published on
DGT en Cifras under "Ficheros de microdatos de accidentes con víctimas". **DGT publishes only the
crash-level table**: there is no public vehicle-level or person-level file. Those tables exist in
the register and are available on request to DGT's Observatorio Nacional de Seguridad Vial. The
description sheet in the 2023 and 2024 workbooks is a stale copy of the 2022 one and must not be
used for validation; the reader takes the first sheet, whatever its name. Each year's rows and
30-day victim sums reconcile exactly with the yearbook series, and the province and month tables of
every yearly workbook, 2020-2025, agree with the microdata (`reports/tables/validation.csv`,
written by `scripts/ingest.py validate`, which `ingest.py all` runs). `TOTAL_VEHICULOS` falls
short of table 2.3 by a few dozen vehicles in 2023 and 2024 (2020-2022 and 2025 are exact); the
check accepts those years within 0.1% because the microdata hold no vehicle-level rows that could
locate the missing units. It cannot see the pedestrians that the Catalan records of 2021 count among
the vehicles, since the table counts them too ("Coding breaks between years", below).

The columns fall into six blocks: identity and time (`ID_ACCIDENTE`, `ANYO`, `MES`, `DIA_SEMANA`,
`HORA`; no calendar day, so specific dates cannot be recovered); location (province, municipality,
zone, road, kilometre post, owner, road type); crash type and counts of victims at 24 hours and 30
days; deaths by road-user type (deaths only: involvement of a vehicle type is not recorded);
junction and priority; and conditions (surface, lighting, weather, fog, wind, visibility, sidewalk,
alignment). There are no driver age or sex, alcohol or drug results, speed, seat-belt or helmet use,
vehicle age or coordinates. Municipality is `00000` for towns under 5,000 inhabitants, and empty for
the 2,208 interurban crashes of the three Basque provinces in 2016. The road name is "No
inventariada" with a null kilometre post for most urban crashes
(`reports/tables/missingness_by_year.csv`).

### Missing-value states

These stay distinct (`src/dgt_stats/codes.py`):

| State | Encoding in file | Example |
|---|---|---|
| Not specified / not reported | `999` | weather, priority regulation, traffic level; in the Balearic and Canary provinces an island left empty or coded `0`; "No inventariada" as the name of an interurban road coded to the State, a region or a provincial council; a kilometre post of `0`, `1000` or `9999` on a road with no name |
| Not applicable | `998` | sidewalk on interurban road, alignment on urban street; the undocumented island code `0` outside the island provinces |
| Explicitly unknown | a named code (`6` traffic level, `9` surface, `7` weather, `18` visibility, `4` alignment); also `17` ("other restrictions") for the visibility in the Catalan records of 2021 and 2023-2025 | police attended but could not determine |
| Empty | `None` | island outside the island provinces (the dictionary's "No aplica"), kilometre post, fog and wind when absent, junction detail away from a junction |

Missingness also depends on the province: most fields have unrecorded shares that differ between
provinces, and the four Catalan provinces differ from the rest in several fields below.

In the four Catalan provinces three fields are filled in according to the outcome, in every year
2016-2025. Off urban streets, `TRAZADO_PLANTA` is `4` (unknown) for 99.8% of the crashes without a
death or a hospital admission within 24 hours and for 31.0% of those with one (1.4% and 0.8%
elsewhere). In rain, `CONDICION_FIRME` is `1` (dry) for 67% of the crashes with such an outcome
and 2% of the others (2-3% of both elsewhere). Between 01:00 and 04:59 (`HORA` 1 to 4), dark all
year, `CONDICION_ILUMINACION` is `1` (daylight) for 21.2% of the crashes with such an outcome and
6.2% of the others (1.0% and 2.6% elsewhere). None of the three describes the crash reliably in
those records: the association analysis does not read them, nor the weather, there
(`features.NOT_READ_FIELDS`; counts by province in `reports/tables/q3_outcome_recording.csv`).
In that table, in `q3_crash_type_recording.csv`, `q3_city_year_recording.csv` and
`dgt_audit_fall_coding.csv`, "severe" means a death or a hospital admission within 24 hours, the
counts the police know when they fill in the form; the regressions' outcomes are counted at 30 days.

Elsewhere the outcome shows in which crashes are left unrecorded. Outside the Catalan provinces the
crashes with a death within 30 days leave the weather unrecorded in 2.7% of cases against 7.8% of
the others, and the road surface in 1.3% against 2.8%. Most of that gap comes from where crashes
happen: deaths are more common on interurban roads, whose crashes are recorded more fully, and on
urban streets alone the shares are 7.5% and 11.4% for the weather and 3.3% and 4.3% for the
surface. Nine fields pass the recording rule (a factor of 1.5 between the two groups, counting a
field only where at least 1% of the crashes without a death leave it unrecorded) in the Catalan
provinces or the rest of Spain (`dgt_coding.outcome_recording`;
`reports/tables/dgt_audit_outcome_recording.csv`, by region and zone). Outside the Catalan
provinces the association analysis keeps missing values as levels of their own (merging those with
fewer than 500 crashes into the reference level), which it fits and reports but never reads as an
effect.

Within one municipality, year and zone, where the place is held fixed, some cities' records fill
fields in according to the outcome as the Catalan provinces' do. The same rule, applied outside
Catalonia to each municipality (`COD_MUNICIPIO`), year and zone with at least 30 crashes with a
death or a hospital admission within 24 hours ("severe" in the table below), finds a field
unrecorded at least 1.5 times as often among the other crashes, with at least 150 crashes leaving it
unrecorded and a gap that a Fisher exact test of the two shares (two-sided) puts beyond chance, p
below 1% once corrected by Holm's method for the 50 fields of cells with as many crashes
(`features.cell_p_values` and `features.cell_p_holm`, the table's `p_value` and `p_holm`), in five
city-years, each on the city's urban streets: Donostia/San Sebastián (`20069`) in 2023 (weather and
surface) and 2024 (lighting, weather and surface), Málaga (`29067`) in 2018 (weather and surface),
Santa Cruz de Tenerife (`38038`) in 2019 (junction, lighting and weather) and Vitoria-Gasteiz
(`01059`) in 2022 (surface). In Donostia/San Sebastián's 2023 street crashes, for example,
`CONDICION_FIRME` is `9` for 99.8% of the crashes without such an outcome and 4.9% of those with
one. The test keeps a small cell's sampling noise out of the list, and the correction keeps the
chance that sampling alone names any cell at most 1%: Málaga's 2019 street crashes pass the factor
for the surface (13.1% of the 2,415 crashes without such an outcome unrecorded, 7.0% of the 86 with
one) but not the test (p = 0.10), and Madrid's (`28079`) pass it for the weather (1.8% of the 10,132
without such an outcome, 0.2% of the 530 with one, p = 0.0016) but not once corrected (0.06), so the
analysis reads those fields there. It does not read the fields of the five city-years: every crash
of the city's streets that year, 4,335 in all, takes the level "not read (city-year)" in the field
(`features.city_year_rows`; `reports/tables/q3_city_year_recording.csv`, every municipality, year
and zone with at least 30 severe crashes). Read as recorded there, those fields move no recorded
circumstance's odds ratio by as much as 1%, but they fill most of the lighting's "not specified"
level, whose odds ratio of a death is then 0.42 (`reports/tables/q3_city_year_sensitivity.csv`).

### Coding breaks between years

Never read a share in these fields as a trend across the years named without checking it year by
year and province by province.

- The towns whose crashes the records cover change from year to year (`dgt_places.town_coverage`;
  `reports/tables/dgt_audit_town_coverage.csv`, crashes in towns by municipality, year and month).
  Of the 95 municipalities with at least 150 crashes in towns in some year, 32 have a low year, one
  with under a third of their most: Málaga has 49 in 2016 and 3,155 in 2025, Las Palmas de Gran
  Canaria 7 in 2017 and 808 in 2019, and Elche 10 in 2021 and 790 in 2023. Through the
  municipalities that enter or leave a low year, a region's crashes in towns change by 10% or more
  from the year before in Andalusia (2018), the Canary Islands (2019), Cantabria (2019), Castile and
  León (2020 and 2021), Galicia (2019) and the Valencian Community (2020 and 2022;
  `dgt_places.region_moves`), and the crash explorer names those regions wherever a selection takes
  in their crashes in towns of those years or of the year before. Spain's crashes in towns rise 3.0%
  from 2016 to 2025; without the 32 municipalities they fall 4.5%. Shares move with the coverage
  too: in the low years 28% of these municipalities' recorded crashes in towns had a death or a
  hospital admission within 24 hours, against 7% in their other years. Some single months are thin
  as well: 46 of them, in 21 of the 124 municipalities with at least 600 crashes in towns over the
  ten years, hold under a quarter of the median of the twelve months around them, and 2 of those
  hold no crash (`dgt_places.thin_months`, which reads neither the months of the 2020 lockdown nor
  those with a median under 15). Sevilla's records have 33 and 26 crashes in towns in September and
  October 2023, against medians of 225 and 229, and Valencia's 2 in December 2016, against 157.5.
  Never read a town's or a region's crashes in towns, or a share of them, as a trend without looking
  at these counts.
- The people admitted to hospital per crash fall by more than a third from one year to the next,
  while the crashes hold, in Madrid city's records of 2019 (921 people to 560, with 11,413 and
  11,288 crashes) and in Valencia city's of 2018 (205 to 106, with 1,979 and 2,069) and 2023 (316 to
  85, with 2,427 and 2,647; `dgt_places.town_admissions`;
  `reports/tables/dgt_audit_town_admissions.csv`, people admitted within 30 days by city, year and
  month). Each fall comes with the turn of the year: the last four months before it and the first
  four after hold 319 and 174 people in Madrid, 63 and 32 in Valencia in 2018, and 124 and 17
  in 2023. So they are read as changes in how the records count the people admitted. The rule
  compares the 88 pairs of consecutive years, in 17 cities, with at least 300 crashes in both and 60
  people admitted in the first, and asks that the crashes be at least 90% of the year before's and
  that chance not explain the fall (a binomial test, p below 5% shared among the 88 pairs):
  L'Hospitalet de Llobregat's fall of 2025, 65 people to 44, meets all but the last (p = 0.007). Do
  not compare the people admitted across those years in those cities. Madrid's step also enters
  Spain's admissions: their fall over 2013-2019 is 2.1% a year, and 1.7% had Madrid city kept its
  rate per crash of 2018 in 2019 (`dgt_places.trend_without_step`). The association analysis's
  second outcome, a death or a hospital admission within 30 days, takes the records as they are; its
  refit without Madrid city's records of 2016-2018 leaves out the years before that step.
- `SECUENCIAL` is renamed `ID_ACCIDENTE` from 2021; identifiers restart at 1 each year, so the key
  is (`ANYO`, `ID_ACCIDENTE`). `TOT_VMP_MU30DF` exists from 2020 (earlier personal-mobility deaths
  are counted under "Otro"); `TOT_VMP_MU24H` only in 2020.
- 2016 is a separate reporting regime for the condition fields: `VISIB_RESTRINGIDA_POR = 999` falls
  from about 32% to 10% in 2017, `CONDICION_FIRME = 9` falls, and fog flags rise from under 1% to
  several per cent, a rise that is Barcelona's alone: its records code fog in 33-45% of crashes a
  year from 2017. The Servei Català de Trànsit's file records fog in the same number of the
  province's crashes with a death or a hospital admission within 24 hours in every year of
  2016-2023, so the two files carry the same coding
  (`reports/tables/dgt_audit_presence_coding.csv`). Treat 2016 as not comparable to later years.
- `CONDICION_METEO = 999` falls from about 10% in 2016-2018 to 0.5% or less from 2019: Madrid city's
  records (municipality `28079`) give it to 94% of their crashes a year in 2016-2018 and to none
  after. In the same years they give 999 to the visibility of 94-97% of their crashes a year and to
  the traffic level of 94%, and after them to none and to at most 0.5%
  (`reports/tables/dgt_audit_place_coding.csv`).
- `TIPO_VIA = 14` ("Otro") rises from 2.9% of crashes in 2016 to 17.2% in 2024 and falls back to
  2.0% in 2025, while `TIPO_VIA = 9` ("Calle") falls from 59.9% to 47.5% and returns to 62.7%: the
  four Catalan provinces record no crash as a street in 2024 and code their streets as streets again
  in 2025, so the switch lasted one year. Use a collapsed road grouping; the street/other split is
  not comparable across 2023-2025. The association analysis reads code 14 in those provinces' 2024
  street zone as a street (`features.road_codes`, a rule that finds 2024 alone;
  `reports/tables/q3_road_coding.csv`), and the "other" road group is reported for the years before,
  of and after the switch apart: 83% of its crashes are on urban streets in 2024, against 43% in
  2016-2023 and 43% in 2025 (`reports/tables/q2_other_road_by_period.csv`). The toll/free motorway
  distinction (`TIPO_VIA` 1 and 2) is unusable (the toll share falls from about 2% to 0.4% in 2022,
  2024 and 2025), so the two are always pooled.
- `TITULARIDAD_VIA = 5` ("Otra") rises from 1.6% of crashes in 2016 to 22.0% in 2024 and 24.2% in
  2025, most of it in the four Catalan provinces, whose records code most of their crashes so from
  2023 (and many in 2021). The three Basque provinces add 609-661 crashes a year with
  `TITULARIDAD_VIA = 5` from 2021, most of them on N- roads (see below). The Catalan records code
  the owner by the outcome in every year: over 2016-2024 they code 67% of their non-fatal interurban
  crashes on numbered roads, Barcelona's rondes inside the city aside, as on a municipality's or
  another body's road (`TITULARIDAD_VIA` 4, 5 or 999), against 19% of the fatal ones (5% and 3%
  elsewhere), and over 2016-2025 73% of all their non-fatal interurban crashes as 4 or 5, against
  27% of the fatal ones (8% of both elsewhere). The two codes take turns: 4 in 2016-2020 and 2022, 5
  in 2021 and 2023-2025 (3,660 crashes coded 4 and 151 coded 5 in 2020; 56 and 4,865 in 2021;
  `reports/tables/road_class_owner_coding.csv`). In 2025 they also code nearly every crash on the
  State's roads as "Otra" (1,959 of 2,086). A rule read on every province and year
  (`dgt_coding.state_roads_coded_other`) finds the province-years whose records code more than half
  of their interurban crashes on roads named A-, AP- or N- as off the measured networks: the four
  Catalan provinces in 2025 (89-97% of those crashes, against at most 28% in any year before), and
  Gipuzkoa in 2021-2025 and Bizkaia in 2022-2025, whose records code the N- roads to another body
  from 2021 (below; Bizkaia's share in 2021 is 48%). A name rule reads every one of those
  province-years back onto the networks, and the build stops if the rule finds a province-year that
  no name rule reads, or finds the Catalan provinces other than all four together in every year from
  the first to the last (`dgt_coding.detector_checks`; `reports/tables/dgt_audit_detectors.csv`). Of
  their interurban crashes on roads named A-, AP- or N-, 80-87% a year are coded
  `TITULARIDAD_VIA = 1` in 2016-2024 and 6% in 2025 (124 of 2,086), and in 2025 the records keep
  that code almost only for crashes with a death or a hospital admission within 30 days: 120 of the
  124, or 57% of the crashes with such an outcome and 0.2% of the others, against 80-86% and 80-88%
  a year before. The State's roads with other names change the same way: the B-23, B-30, T-11, B-40,
  B-24, B-22 and LL-11, coded the State's in 78-100% of their interurban crashes over 2016-2024 and
  in 0-3% in 2025, and the B-10 and B-20 outside Barcelona city, 121 of their 174 crashes in 2024
  and 3 of 206 in 2025. So do the deaths on the Generalitat's C- roads: 53-78% a year are coded
  `TITULARIDAD_VIA = 2` in 2016-2024 and 15 of 53 (28%) in 2025, and those coded municipal or other
  rise from 12-28 a year to 38 in 2025. Not every road named A-, AP- or N- is the State's: in
  2016-2024 the records code none of the 204 interurban crashes on the N-150 as the State's, 17 of
  the 38 on the N-152, and 78 of the 1,042 on the N- roads with a letter after the number, such as
  the N-141C and the N-340A. The analyses that need the owner, those of the kilometres the Ministry
  measures on the networks of the State, the regions and the provincial councils, read a Catalan
  crash on a numbered road of the State, the Generalitat or a Diputació (A-, AP-, N-, LL-, C-, B-,
  BV-, BP-, GI-, GIV-, GIP-, L-, LV-, LP-, T-, TV- and TP-) as on those networks in every year,
  whatever its owner code, as they read a Basque crash on a numbered road (below); Barcelona's
  rondes inside the city, which the city runs, and roads without a number keep the code
  (`dgt_coding.on_measured_network`, which the road-type comparison, `road_class.km_coverage`, and
  the coverage share both read; `reports/tables/dgt_audit_recodings.csv`). Never read the owner as a
  trend from 2021, nor the Catalan owner in any year as the road's network.
- Within one region's records, crashes also move from one road group (`derive.ROAD_GROUP_BY_TYPE`,
  the crash explorer's road types) to another within a zone from one year to the next.
  `dgt_coding.road_group_breaks` flags a group whose crashes, and whose share of its zone's crashes,
  both change the same way by at least 40% of the year before and by at least 150 crashes, or by at
  least 50 where it has none in one of the two years, and names the numbered roads that change group
  with it (`reports/tables/dgt_audit_road_breaks.csv`: 22 changes, in the records of six regions).
  The Balearic Islands' records hold 55 interurban crashes on autovías in 2021 and none from 2022,
  51 of them on the MA-20, which they code as a motorway from then on. On interurban roads the
  Basque Country's records move them from "other" to conventional roads in 2017 (other 1,355 to 226,
  conventional 331 to 1,229) and the other way in 2021 (other 194 to 589, conventional 1,163 to
  882). These are moves of the road type, not of the owner: the Basque records give `TIPO_VIA = 14`
  ("Otro") to 1,213 interurban crashes in 2016 and 77 in 2017, and to 71 in 2020 and 463 in 2021,
  442 of them on A-, BI-, GI- and N- roads. The Basque name rule (`dgt_coding.basque_numbered_road`)
  reads a road's name for its network, not its type, so those crashes stay outside both classes of
  the road-type comparison. On urban roads the Basque "other" crashes go from 196 to 399 in 2021 and
  from 333 to 522 in 2024, and the Valencian Community's from 290 to 132 in 2022. Murcia's records
  move urban crashes from "other" to streets in 2017 (other 428 to 34, streets 1,500 to 1,952), and
  Madrid's record almost no crash on an urban autovía (`TIPO_VIA = 3` in the urban zone) from 2019:
  601 in 2018, all of them in `ZONA = 4` and most of that code's crashes that year (below), and 1 in
  2019, while streets go from 12,623 to 13,309; on interurban roads they code the M-40 and the M-45
  as autovías in 2024 and as motorways in 2023 and 2025 (crashes on motorways 596, 311 and 535 in
  the three years, on autovías 1,044, 1,144 and 901). The four Catalan provinces' records put 232
  interurban crashes in "other" in 2020, against none in 2019 and 2021, and 1,226 in 2023, against
  none in 2022, then 538 in 2024 and 43 in 2025; of these, 481 in 2023 and 476 in 2024 are on the
  B-10 and the B-20. On roads through towns they put 364 crashes in "other" in 2023, against 1 in
  2022, while those on conventional roads fall from 885 to 508; in 2024 their streets go from 14,634
  crashes to none, and in 2025 back to 15,179, while their urban crashes in "other" fall from 14,993
  to 98. On roads through towns they code 51-170 crashes a year as on urban streets in 2016-2022,
  none in 2023 and 2024, when they code 364 and 644 as "other", and 775 in 2025, 276 of them on
  Barcelona's rondes inside the city, against 15 as "other" (`catalan_crossings`,
  `catalan_crossing_other` and `catalan_crossing_street` in
  `reports/tables/dgt_audit_recodings.csv`); the association analysis's urban-crossing rows on
  another road and on an urban street, 84% and 86% of whose crashes are Catalan, rest mostly on
  those codes. Never read a road group's series across those years in those regions.
- `TIPO_VIA = 5` (dual-carriageway conventional road) falls from 6.8% to 1.8% of crashes between
  2020 and 2021 while `TIPO_VIA = 6` rises from 17.9% to 21.4%, so that their sum goes from 24.7% to
  23.2%: the dual/single carriageway split is not comparable across 2020-2021, so conventional roads
  are taken as codes 4 to 6 together. Code 4 is the road for motor vehicles ("Vía para
  automóviles"), with 994 crashes and 45 deaths in 2016-2025.
- `ZONA = 4` (urban motorway or dual carriageway) falls from 0.6-0.7% of crashes in 2016-2018 to
  0.1% or less a year in 2019-2024, except 0.4% in 2021 (390 crashes, none of them in the four
  Catalan provinces), and is 0.15% in 2025, when 90 of the 154 are crashes on the B-10 and B-20
  outside Barcelona city that the 2025 records code as urban motorways (below), which the
  association analysis and the road-type comparison read as interurban; without them it is 0.06%.
  Madrid city's records give it to 617, 580 and 601 crashes in 2016-2018 and to eight from 2019:
  62% of all the crashes with that zone in 2016-2025 are Madrid city's of 2016-2018, and 64% of the
  2,813 that the association analysis reads in it. Madrid city's fall from 2019 leaves the grouped
  zone unaffected, while the 2025 rondes move from its interurban group to its urban one (below).
  The association analysis keeps the zone and reports its odds ratios with and without Madrid
  city's 2016-2018 records (`reports/tables/q3_regime_sensitivity.csv` and
  `reports/tables/q3_regime_locations.csv`).
- `TIPO_ACCIDENTE`, the crash type, is coded differently in some places and years (counts by place,
  year and code in `reports/tables/dgt_audit_place_coding.csv`, from `dgt_coding.place_coding`):
  - The four Catalan provinces never use code 10 (fall) or 5 (chain collision), and use 8 (animal
    struck) only from 2023. Their falls carry code 9 (overturn on the carriageway), except most of
    Barcelona city's in 2016 (below): in every province and year 2016-2023, as many of their crashes
    with a death or a hospital admission within 24 hours carry code 9 as the Servei Català de
    Trànsit file counts falls on the road ("Caiguda en la via";
    `reports/tables/dgt_audit_fall_coding.csv`). The association analysis reads code 9 in those
    provinces as a fall (`features.CATALAN_FALL_CODE`), which also moves their few true overturns
    there.
  - Barcelona city's records (municipality `08019`) move most rear-end collisions (4) to "other"
    (20) between 2016 and 2018: 2,400 rear-end collisions in 2016, 690 in 2017 and at most 106 a
    year after, while "other" goes from 5% of the city's crashes to 24% and then at least 29%. Code
    9 goes from 25 crashes in 2016 to 715 in 2017, and code 19 (other run-offs to the right) from
    807 to 199. In 2016 the city's records give code 9 mostly to the falls with a death or a
    hospital admission within 24 hours, and code 19 to most of the others: 16 of the 25 crashes
    coded 9 had such an outcome, as many as the Servei Català de Trànsit file counts falls in the
    city that year, and the other nine had neither, against 2 of the 807 coded 19 and 2-7% of those
    coded 9 in each later year, while codes 9 and 19 together hold 832 to 914 crashes a year in
    2016-2018; from 2017 they give "other" to at most 1.2% of their crashes with such an outcome a
    year and to 25-34% of the others (`reports/tables/dgt_audit_city_coding.csv`, from
    `dgt_coding.city_coding`; the checks are `dgt_coding.city_checks`). The city's records also give
    the crash type according to the outcome: "other" is 0.6% of their crashes with a death or a
    hospital admission within 24 hours and 28% of the others, and rear-end and chain collisions
    10.5% and 4.6%. Every other city and province with at least 300 such crashes gives "other" at
    least 0.25 times as large a share of them as of the others, and rear-end and chain collisions a
    smaller share. The association analysis does not read the crash type there
    (`features.CITY_NOT_READ_FIELDS`; `reports/tables/q3_crash_type_recording.csv`).
  - Madrid city's records code two to five head-on (1) and 62 to 66 side collisions (3) a year in
    2016-2018, against 162 to 212 and 551 to 965 from 2019, and give the run-off codes (11 to 19)
    to 1-2% of their crashes a year, against 7-10% from 2019.
  - The Basque Country's records give no crash code 10 (fall) in 2016, against 307 to 654 a year
    after, and give code 5 (chain collision) to 8% of their crashes in 2016, against at most 2%
    later. In 2017-2020 they give code 6 (collision with an obstacle) to 9-10% of their crashes a
    year and the run-off codes to 4-5%, against 1% and 17% in 2016 and 1-3% and 21-28% from 2021,
    while the rest of Spain's records hold both shares steady. They give "other" (20) to 12-18% of
    their crashes a year in 2016-2020, against 2% in the rest of Spain's records, then to 32% in
    2021 and to 3-4% from 2022. They give code 7 (pedestrian struck) to 167 crashes in 2021, 4% of
    theirs, against 7-11% in every other year, and in Bilbao to 183 of 601 crashes in 2016 and to
    none of 702 in 2017. They give code 9 (overturn on the carriageway) to 4-8% of their
    crashes a year in 2016-2022, against 0.6-0.8% in the rest of Spain's records, and to 1-2% from
    2023, while code 10 (fall) goes from 6.5-9.9% of their crashes a year in 2017-2021 to 12.7-14.6%
    from 2022, against 6.6-8.9% and 9.7-10.2% in the rest of Spain's records in the same years
    (12.7% against 10.2% in 2025). Some of their falls may have carried code 9 until then, as all
    the Catalan records' falls do, but the Basque records use both codes in every year from 2017, so
    the two cannot be told apart crash by crash. The association analysis reads their code 9 as
    published, as a run-off or overturn; refitted without the Basque Country's records, no crash
    type's odds ratio moves by more than 6% (for a death, that of a run-off or overturn stays at
    2.15 and that of a fall goes from 0.76 to 0.78; `reports/tables/q3_regime_sensitivity.csv`).
  - The crash explorer reads code 9 in the four Catalan provinces as a fall too (`crash_cells`,
    through `features.crash_type_codes`), so it counts no Catalan overturn; Barcelona city's crashes
    coded 19 in 2016, most of them falls without a death or a hospital admission within 24 hours,
    count as run-offs there. Wherever a selection picks a crash type or breaks crashes down by it, a
    note names each set of records above whose region and years the selection includes, and for one
    region says what those records do in the years selected: the Catalan provinces' in every year;
    Barcelona city's in every year, by the outcome (codes 9 and 19 in 2016, "other" from 2017);
    Madrid city's in 2016-2018, with their head-on and side collisions and their run-off codes (11
    to 19), which they give to 1-2% of their crashes a year against 7-10% from 2019; and the Basque
    Country's in every year: no code 10 and 8% code 5 in 2016, code 6 (collision with an obstacle)
    for 9-10% of their crashes a year and the run-off codes for 4-5% in 2017-2020, against 1-3% and
    17-28% in their other years, "other" for 12-18% a year in 2016-2020 and 32% in 2021 and code 9
    for 4.0-8.4% in 2016-2022, against 2% and 0.6-0.8% in the rest of Spain's records and 3-4% and
    1.0-1.8% in their own later years, and code 10 for 12.7-14.6% from 2022, against at most 9.9% in
    their earlier years and 9.7-10.2% in the rest of Spain's records in the same years, shares the
    note prints to a tenth of a per cent because the gap narrows in the later years
    (`dgt_coding.crash_type_codings`, which takes those years from the checks on the place table,
    `regional_break_checks`). The city-years whose junction, lighting, weather or road surface the
    association analysis leaves unread (`q3_city_year_recording`) change none of the explorer's
    figures, which count crashes by none of those fields; the build stops if they ever do.
- Some records code missing values their own way in some years. The Basque Country's give the
  weather, road surface and alignment "unknown" to 60%, 49% and 13% of their 2016 crashes, against
  at most 24%, 25% and 2% later, and give lighting, weather and surface "not specified" to 463
  crashes each in 2024. The later peak of the first two, in 2023, comes from Donostia/San
  Sebastián's street crashes, whose records fill both fields in according to the outcome that year
  (above): among the Basque crashes of that year outside those streets the shares are 14% and 14%.
  Andalusia's give the weather "unknown" to 9-20% and the road surface to 9-19% of their crashes a
  year in 2016-2018, against at most 3% and 2% from 2019. The association analysis keeps these
  missing values as levels of their own, except in the city-years above, and is refitted without
  the Catalan provinces' records, the Basque Country's, Madrid city's of 2016-2018 and Andalusia's
  of 2016-2018 in turn (`models.REGIMES`; `reports/tables/q3_regime_sensitivity.csv`).
- `NUDO = 1` (at a junction) rises from 38-40% of crashes in 2016-2022 to 43.5-43.7% in 2023-2025,
  and `NUDO_INFO = 999` (junction type not specified) from 0.5-0.7% of crashes a year in 2016-2022,
  except 2.8% in 2018, to 14.5-15.1% in 2023-2025 (1-2%, 7% and 28-29% of the crashes whose
  junction-type field is not empty). From 2023 the four Catalan provinces code `NUDO` the wrong way
  round (their at-junction share goes from 35-42% to 62-64%, elsewhere it stays at 37-40%, a total
  that hides jumps in single cities' records, below; on the crashes both files hold, DGT's 2023
  Catalan crashes coded at a junction match the Servei Català de Trànsit file's crashes between
  junctions), and every crash they code at a junction carries `NUDO_INFO = 999`: 99.5% of the
  crashes with that code in 2023-2025 are theirs. Never read the junction share as a trend across
  2022-2023, and flip Catalan junction codes from 2023 before using them.
- The share of a city's crashes at a junction, with those Catalan codes flipped, changes by 15
  points or more from one year to the next in some cities' records: outside Catalonia, Madrid's in
  2017 (53% to 33%), Sevilla's in 2017 (2% to 18%) and 2018 (18% to 40%), Bilbao's in 2017 (0% to
  34%) and 2021 (36% to 9%), Vitoria-Gasteiz's in 2021 (28% to 7%) and Donostia/San Sebastián's in
  2023 (35% to 5%); in Catalonia, Terrassa's in 2017 (50% to 22%) and 2019 (28% to 49%). The rule
  reads every municipality with at least 300 crashes in both years and asks that the change move at
  least 100 crashes (`features.city_coding_table`; `reports/tables/q3_city_junction_hour.csv`). The
  association analysis reads the flag there as recorded: refitted without the 26,240 crashes of the
  years in which such a city's share lies 15 points or more below its highest, the junction's odds
  ratio goes from 0.70 to 0.69 for a death and from 0.88 to 0.87 for a death or a hospitalisation
  (`low_junction_years` in `reports/tables/q3_regime_sensitivity.csv`).
- `HORA` has no code for an hour not recorded, and some records seem to use 0 for it: 262 of the 327
  crashes at hour 0 in Bilbao's records of 2021-2024, Getxo's of 2021-2023, Ceuta's and El Puerto de
  Santa María's of 2020 and Terrassa's of 2018 are coded in daylight. The rule reads every
  municipality and year with at least 100 crashes, and finds those that code at least five of them,
  and at least 3% of the year's, both at hour 0 and in daylight (`hour_filled` in the same table).
  The association analysis reads the crashes at that hour as crashes between midnight and 06:59;
  refitted without them, the odds ratio of those hours stays at 1.45 for a death and at 1.25 for a
  death or a hospitalisation (`hour_zero_filled` in `reports/tables/q3_regime_sensitivity.csv`).
- `TOTAL_VEHICULOS` counts the pedestrians struck among the vehicles in the four Catalan provinces'
  records of 2021: 9 of their 2,306 crashes with a pedestrian struck (`TIPO_ACCIDENTE = 7`) have one
  vehicle, against 96-98% a year in their other years and 92-94% in the rest of Spain. A rule read
  on every province and year, fewer than half of those crashes with one vehicle, finds those four
  province-years and no other (`features.pedestrians_among_vehicles`;
  `reports/tables/dgt_audit_detectors.csv`); the next lowest share is 70%, Sevilla province's in
  2024, where it is 70-80% in every year, against 95% in the other provinces together. The files do
  not say what the further units are, and the association analysis reads those counts as recorded,
  so some of Sevilla's pedestrians may stand among its vehicles too. DGT's yearly table 2.3 holds
  the same units among those of unknown type ("Se desconoce": 719 in 2020, 3,794 in 2021 and 1,221
  in 2022). The files do not say how many pedestrians a crash struck, so the association analysis
  leaves the vehicle count of those 2,306 crashes unread.
- `VISIB_RESTRINGIDA_POR` and `CONDICION_NIVEL_CIRCULA` change their code for a value not known in
  the four Catalan provinces' records. Those give the visibility as `18` (unknown) on 96% of their
  crashes a year in 2016-2020 and 2022, and never in 2021 and 2023-2025, when 60-61% carry 999 and
  35-36% code `17` ("other restrictions"). So code 17 is read as unknown where a province's records
  give it to more than 10% of their crashes in a year, which only those province-years' do
  (`codes.UNKNOWN_BY_OTHER_CODE`; the `visibility_*` counts of
  `reports/tables/dgt_audit_detectors.csv`), and the visibility is unrecorded in 28-29% of Spain's
  crashes a year from 2021. The traffic level goes from `6` (unknown) to 999 in the same records and
  years, which takes `CONDICION_NIVEL_CIRCULA = 999` from about 10% of Spain's crashes in 2019, 2020
  and 2022 to 32-34%; in 2016-2018 it is on 18-20%, more than half of them Madrid city's. The Basque
  records put 999 in the traffic level alone on 406-840 of Bizkaia's crashes a year in 2017-2020 and
  549 of Gipuzkoa's in 2023, and in all five condition fields (surface, lighting, weather, traffic
  level, visibility) of 463 crashes, 11% of theirs, in 2024. `TITULARIDAD_VIA = 999` is on 14.8% of
  the rows of 2021, 13,280 crashes on urban streets (`ZONA = 3`), all but one of them Catalan. Never
  run complete-case trend comparisons on these fields.
- In the three Basque provinces `TITULARIDAD_VIA` follows the year, not the road. The N- roads are
  coded 3 (provincial council) in 2016-2020 and 5 ("Otra") from 2021 (348-457 interurban crashes a
  year coded 3, then 392-491 coded 5); in 2017-2020, 8-11% of the interurban crashes on numbered
  roads are coded 4 (municipal), against at most 0.2% in the other years; the A-8 in Bizkaia is
  coded 5 in 2016, and the AP- roads, coded 1 or 3 until 2020 (857 of 862 crashes), are coded 2
  from 2021. The rule for the State's roads (above) finds the N- roads' change only where it leaves
  more than half of a province's interurban crashes on roads named A-, AP- or N- off the measured
  networks: in Gipuzkoa from 2021 and Bizkaia from 2022, not in Bizkaia in 2021 (48%) or in Álava in
  any year (at most 19%, its N- roads carrying fewer of those crashes than its A- roads, coded 3).
  No rule finds the municipal codes. The Ministry's yearbook counts the Basque provincial councils'
  networks with the regional ones (note (2) of its table 1.2.13), so
  `dgt_coding.on_measured_network` counts a crash on a numbered Basque road (A-, AP-, N-, BI-, GI-)
  as on the measured networks whatever its code (`road_class_basque_owner_coding`). In 2016 the
  Álava and Gipuzkoa records leave most of their roads unnamed: no crash is on a GI- road (480
  in 2017) and, in Álava, none on an A- road but the A-1, while "No inventariada" holds 871 of the
  two provinces' 1,239 interurban crashes (20 in 2017). For those crashes the owner code alone
  decides: 863 are coded 3 and counted, and 8, with 1 death, are coded 5 and left out. Across Spain
  "No inventariada" marks the urban crashes, where no road name applies, and the interurban crashes
  coded to a municipality, another body or no stated owner (1,040 records in 2016, those 8 among
  them, and 1,026 in 2025), which the validation profile also counts as a road name not applicable;
  on an interurban road coded to the State, a region or a provincial council it leaves a numbered
  road unnamed, so the profile counts it there as a road name not specified: 944 crashes in 2016,
  863 of them Álava's and Gipuzkoa's, and 90-137 a year in 2017-2025
  (`validate._placeholder_states`, `reports/tables/missingness_by_year.csv`). Of the interurban
  crashes read as not applicable, 765 in 2025 are Catalan (739 coded "Otra", 725 of them as
  conventional roads). The Catalan records code the owner by the outcome, but on the roads they do
  not name they code few crashes to the networks' owners even among the fatal ones: 14 of the 96
  fatal crashes of 2016-2024 and 1-4% of the others a year, against 77-87% and 31-34% a year on the
  numbered roads they name. Were the numbered roads among the unnamed ones coded like the named
  ones, and the others never to those owners, about a fifth of those fatal crashes of 2016-2024
  would be on numbered roads, so most of those unnamed roads carry no number. 2025 is less clear:
  the records name no road for more crashes (below), and code 6 of the 22 fatal ones to the
  networks' owners against 52% of those on the named numbered roads, which by the same reckoning
  puts about half of them on numbered roads, from too few crashes to say more. The profile, like the
  road-owner rule (`dgt_coding.on_measured_network`), reads them by their owner code in every year
  (the `catalan_unnamed_*` counts of `reports/tables/dgt_audit_recodings.csv`).
- In 2019 the records of the Balearic Islands, the Canary Islands and Navarre code 84, 129 and 15 of
  their interurban crashes on numbered roads as off the measured networks, on a municipality's,
  another body's or no stated owner's road, against at most 7, 18 and 2 a year in 2016-2018 and 10,
  62 and none in 2020. No name rule reads those records, so the owner code decides, and it puts
  seven deaths of 2019 off the networks (3, 1 and 3): read as on them, 6.1% of that year's
  interurban deaths would be outside the networks rather than 6.7%, and the deaths on them 0.6%
  more, the base of the long-run comparisons per measured kilometre. `dgt_coding.owner_recodes`
  finds such a year in the regions no name rule reads (at least 10 crashes so coded and more than
  four times the most of the three years before), and the build stops unless the year after codes
  fewer than half as many so (`dgt_coding.detector_checks`). The coverage share keeps the owner code
  in those records, and data.html lists the recoding with the coding breaks. The rule leaves smaller
  rises unflagged. Relative to the most of the three years before, the largest of 2025 is in the
  Murcia records, which code 93 of their 781 interurban crashes on numbered roads off the networks,
  against at most 47 a year in 2022-2024; 27 of them are motorway crashes, 26 on the A-30 and MU-30
  (2 and 1 in 2024), so the road-type comparison counts about 25 fewer motorway crashes in 2025
  (0.2%), too few to change its printed ratios, and none of the 93 had a death, so the share of
  interurban deaths outside the networks does not move. By the same measure the largest earlier one
  is Extremadura's of 2019: 23 crashes, against at most 9 a year before, with 1 death
  (`numbered_coded_off` in `reports/tables/dgt_audit_detectors.csv`).
- `CONDICION_VIENTO = 1` is on 0.2-0.5% of crashes in most years, on 1.1% and 1.2% in 2017 and 2018,
  when Sevilla province's records give it to 858 and 977 crashes, 19% and 22% of theirs, nearly all
  in Sevilla city, and on 24.6% in 2021, when the four Catalan provinces' give it to every crash.
  Both are recording artefacts to keep out of cross-year comparisons
  (`reports/tables/dgt_audit_presence_coding.csv`).
- From April 2017 Barcelona city's records (municipality `08019`) give crashes in the dark
  `CONDICION_ILUMINACION = 5` (street lighting not lit) where they gave 4 (lit): code 5 goes from 7
  crashes in 2016 to 2,420 in 2018 and code 4 from 2,438 to 11, which takes Spain's crashes with
  code 5 from 1,349 to 3,687 (`dgt_coding.city_lighting_change`;
  `reports/tables/dgt_audit_city_coding.csv`). In those records code 5 does not mean an unlit
  street. The association analysis does not read the lighting of the Catalan records (above).
- `KM` is null in about 62% of rows in most years but 46-48% in 2019, 2020 and 2022, where a
  placeholder stands in the empty cell (1000 in 2019, 9999 in 2020 and 2022). From 2021 the Basque
  records also write 0 where they left the cell empty before: on 1,513-1,649 crashes in towns a
  year, against 7 in the five years before, nearly all of them on roads with no name; outside the
  Basque Country 100-290 crashes a year on such roads carry a 0 throughout 2016-2025. The validation
  profile counts the three as not observed where the road has no name (`codes.NUMERIC_PLACEHOLDERS`,
  `validate._placeholder_states`), since 0 and 1000 are true posts of a named road, and the
  kilometre post is then unrecorded in 62-65% of crashes every year. The precision of the posts
  changes too: 81-86% of the Basque ones carry decimals until 2021 and none from 2022, and none of
  the Catalan ones in 2016 and 59-75% after.
- `ISLA = 0`, absent from the dictionary (DGT's 2025 dictionary, a re-save of the same content, does
  not list it either), appears in the Balearic and Canary provinces from 2018: 7 crashes that year,
  102-129 a year in 2019-2020, 320-547 a year in 2021-2024 and 169 in 2025. There every crash is on
  an island, so the code, and an empty island field (376-2,371 crashes a year in 2016-2024 and 531
  in 2025), are read as "not specified", the island not recorded
  (`codes.UNDOCUMENTED_NOT_SPECIFIED`, `codes.status`). Outside the island provinces the code
  appears on 70 crashes in 2024 and on 23,371 of the 97,169 of 2025 (24%): 425 in January and
  February (3%), 14% in March and 26-31% a month from April, nearly all of them urban (23,356), in
  25 provinces (none in Catalonia or the Basque Country). No island applies there, so it is read as
  "not applicable", the meaning the dictionary gives an empty island field ("No aplica";
  `codes.ISLAND_PROVINCES`). An empty island field is not evidence of a mainland crash, since many
  empty rows are in the island provinces. `validate.check_island_codes` checks every year that no
  crash outside the island provinces names an island and that no crash in them names another
  province's island (`codes.ISLAND_PROVINCE`), and notes the crashes with no island named, coded 0
  or empty; a rule read on every year stops the build unless the code 0 is on more than 1% of the
  crashes outside the island provinces from one year to the last and on fewer before
  (`dgt_coding.detector_checks`), so a re-issue that put empty cells in place of the 0 would stop
  the build until it was read again, and would read the same.
- Barcelona's rondes, the B-10 and B-20, are coded as interurban roads (`ZONA = 1`) in every crash
  of 2016-2024 inside the city and in all but two outside it. In 2025 the records code 276 of the
  281 named crashes inside the city as urban crossings (`ZONA = 2`) with the road type of a street
  (`TIPO_VIA = 9`), and 96 of the 206 on the sections outside it as urban motorways or dual
  carriageways (`ZONA = 4`, 90) or urban crossings (6). DGT's own split between interurban roads
  and towns, which its yearbook series follows, moves those 372 crashes into towns: Barcelona's
  crashes on urban crossings rise from 14 to 304, Spain's crashes on urban motorways from 63 to
  154, and Spain's interurban crashes lose all 372. The association analysis, the road-type
  comparison and the share of interurban deaths outside the measured networks read the named ones
  as on interurban roads, by one rule (`dgt_coding.rondes_coded_urban` and
  `dgt_coding.read_as_interurban`, read by `features.zone_codes`, `road_class.crashes` and
  `risk_trends.interurban_network_coverage`); the processed table keeps DGT's codes. One of them,
  outside the city, had a death, which the coverage share counts on the measured networks. The rule
  reads only the crashes that carry the rondes' name, and inside the city the 2025 records name 20
  to 40 a month from January to September, 8 in October and none in November and December, 281 in
  all against 574 in 2024 (outside the city they name them all year): the city's crashes coded as
  on interurban roads fall from 719 in 2024 to 136 in 2025, 412 with those the rule reads as
  interurban, and the city's unnamed crashes on the rondes, in the last months above all, stay in
  towns, where no rule can tell them from other crashes (`dgt_audit_recodings.csv`:
  `barcelona_interurban_zone`, `barcelona_read_interurban`, `barcelona_rondes_last_month`). A rule
  read on every year stops the build unless the records code the rondes as urban roads from one
  year to the last (`dgt_coding.detector_checks`).
- Outside Barcelona city, and the rondes aside, the Catalan records code 485 of their 7,959 crashes
  on numbered roads in 2025 as urban crossings (`ZONA = 2`), 6.1%, against 10.6-13.7% in each year
  from 2020 to 2024 (9.8% in 2016; none in 2017-2019, when they name no road on an urban crossing,
  1,082-1,175 a year); in the rest of Spain the share is 1.8% in 2025 and 1.3-1.9% in 2020-2024.
  `dgt_coding.urban_crossing_falls` reads every year against the years since the records last coded
  no such crash, less the years it flags, and flags a year whose share falls below 75% of their
  lowest while the rest of Spain's stays within its range of them; it needs three such years, so it
  is read from 2023, and finds 2025 alone (threshold 8.0%; 2023's 10.6% is below the 11.5% of
  2020-2022 but above its threshold of 8.6%). A rule read on every year stops the build unless the
  flagged years run to the last (`dgt_coding.detector_checks`). The towns on the N-2 in Barcelona
  province whose crashes on it were coded as urban crossings in 2024 have 61 so coded and 35 coded
  interurban that year, and 4 and 74 in 2025; deaths on Catalan urban crossings of numbered roads
  fall from 11-16 a year in 2022-2024 to 4. Nearly all the others are coded as interurban roads
  (`ZONA = 1`), and no rule can tell which of them were on an urban crossing: DGT's interurban
  counts for 2025 may include some, as on the N-2, and so may the study's, among them the
  conventional roads of the road-type comparison. The association analysis's urban-crossing level,
  two thirds of whose crashes are Catalan, holds 1,275 crashes in 2025 against 1,411 and 1,523 in
  2023 and 2024 (`reports/tables/dgt_audit_recodings.csv`).
- Outside Barcelona city, and the rondes aside, the Catalan records name no road ("No inventariada")
  for 783 of their 8,237 interurban crashes in 2025 (`ZONA_AGRUPADA = 1`), 9.5%, against 4.2-7.7% in
  each year of 2016-2024 (548 in 2024), and for 234 of their 719 crashes on urban crossings, against
  87 of 976; in the rest of Spain the interurban share falls from 1.4% to 1.2%. The rise is spread
  over the year. No rule finds it: the Catalan share rose by 2.5 points in 2025, but it also rose by
  2.1 in 2020 and 2.3 in 2023. Nothing in the records says which of those roads carry a number (see
  the "No inventariada" paragraph above for the fatal crashes' owner codes), and the road type does
  not tell either: in 2025 the records code 769 of the 783 as conventional roads, as they code most
  crashes on the numbered roads they name. The share of interurban deaths outside the measured
  networks reads them by their owner code, and all 16 Catalan deaths it counts outside the networks
  in 2025 are on them, against 4-15 a year in 2016-2024; were all 16 on numbered roads, the share
  would be 6.1% rather than 7.3%, which would move the 2025 comparison per measured kilometre 0.7%
  higher rather than 0.7% lower, still inside the trend's range (`catalan_interurban_*`,
  `catalan_crossing_*` and `catalan_deaths_outside*` in `reports/tables/dgt_audit_recodings.csv`;
  data.html lists the change with those of 2025).
- Fourteen Catalan records of 2025 (11 in Barcelona, 3 in Girona) each hold one victim, who died
  after the first day and not within it, and one vehicle, and none of them records a victim within
  the first 24 hours, which every other record of 2016-2025 but one does. They give a crash type
  (six a pedestrian struck, three a run-off to the right, five "other crash type") and the road
  user killed, but their lighting, weather and road surface are "not specified" and ten give the
  hour as 0. Eleven name no road, seven of them on an interurban conventional road coded to another
  body ("Otra"); the other three name the AP-7, the A-2 and the C-25. No record of 2016-2024 is
  like them. Their circumstances are placeholders, so the study counts their deaths and does not
  count them as crashes: the crash explorer (`crash_cells`) and the road-type comparison
  (`road_class.crashes`) count their deaths and no injury crash for them, and the explorer's
  crashes of 2025 are DGT's less these 14 while its deaths are DGT's; the share of interurban
  deaths outside the measured networks counts the deaths of the ten interurban ones in neither
  group (`deaths_placeholder`), as it would otherwise count the seven on unnamed roads coded "Otra"
  as outside those networks; and the association analysis leaves them out
  (`dgt_coding.placeholder_records`, `features.model_crashes`). DGT's published totals, which the
  validation checks the records against, count them as crashes, and so do the audit tables of
  DGT's coding, which describe how DGT codes its records (`dgt_audit_place_coding`,
  `dgt_audit_junction_coding` and the others); `dgt_audit_detectors` counts them apart from the
  crashes (`placeholder_records`), `dgt_audit_recodings` leaves them out of every count of crashes
  but its total of DGT's records (`crashes`), and `dgt_audit_town_coverage` and
  `dgt_audit_town_admissions` leave them out altogether. The detectors count the records with
  these placeholders in every province (`dgt_coding.placeholder_pattern`), and a rule read on every
  year stops the build if one appears outside the Catalan provinces, with more than one victim or
  vehicle, or in years that do not run to the last (`dgt_coding.detector_checks`).
- The Basque records hold 1,629 crashes in towns in 2025, 20% fewer than the 2,043 of 2024, the
  whole fall in the three capitals (Vitoria-Gasteiz 463 to 279, Donostia/San Sebastián 505 to 333,
  Bilbao 493 to 414) while the other Basque towns go from 582 to 603; their interurban crashes go
  from 2,111 to 2,114, their deaths at 30 days from 46 to 56, and Spain's crashes in towns rise from
  66,224 to 67,612. Part of the fall is in the recording: Donostia/San Sebastián's records hold no
  crash in towns in July 2025, against 51 to 92 in the Julys of 2016-2024, and in Vitoria-Gasteiz
  and Donostia/San Sebastián, where the fall is largest, the crashes with a death or a hospital
  admission within 24 hours go from 75 to 85 while the others go from 893 to 527
  (`dgt_places.fall_recording`). The records, which the Basque traffic authority supplies, do not
  say what changed, so the fall is not read as a change in safety. `dgt_coding.basque_town_falls`
  flags a year whose Basque crashes in towns fall by more than a sixth while their interurban
  crashes change by less than 5%: the flag logs a warning when the audit tables are written and adds
  the same caveat to the coding breaks on data.html and to the crash explorer where the Basque
  Country is chosen or the crashes are broken down by region, and stops nothing.
- Other codes jump in single provinces and municipalities. A scan of every coded field
  (`dgt_places.code_jumps`; `reports/tables/dgt_audit_code_jumps.csv`) lists 1,070 jumps from one
  year to the next, 358 in provinces and 712 in municipalities: changes of at least 20 points in the
  share of a place's crashes given one code, and of at least 150 crashes at the smaller year's
  total, with the right-of-way flags counted as one field. Of them, 837 are in fields the
  association analysis does not read. The scan misses changes that are spread over more years or
  move fewer crashes: Barcelona city's lighting and crash types (above) are not in it. Do not
  compare a code's share of a place's crashes across a year listed for it.

## DGT official tables (`dgt/tables/`)

| File | Coverage | Content |
|---|---|---|
| `series_historicas_2025.xlsx` | 1993-2025 | annual series: crashes, victims (30 days) and deaths (24 hours and 30 days), by month, province, sex, age, pedestrians, driver deaths by vehicle type, rates per fleet and population (originally `Series-Historicas-Anuario-Accidentes-2025.xlsx`, last updated on 3 December 2026, as DGT's page states; it replaced the 2024 edition, which nothing reads any more) |
| `tablas_estadisticas_2020.xlsx` ... `_2025.xlsx` | one workbook per year | the yearbook's statistical tables with the same sheet names: province and month totals (1.1, 3.1), vehicles involved by type (2.3), victims by mode (2.2), drivers by age and sex (4.1.1, 4.2), drivers who left the scene by age group (4.4, read for the driver-age year, 2025: `io_tables.read_table_4_4_fled`), driver infractions (6.1). The 2025 workbook changes the layout only of sheets the study does not read (7.4, 8.1, 8.3) |
| `chapters/<2014..2019>/grupo_4`, `grupo_6` | 2014-2019 | the same tables 4.1.1, 4.2 and 6.1 for the earlier years, from the chapter workbooks of those years (chapter 4: drivers; chapter 6: infractions). 2014 is `.xls`. The 2015-2018 workbooks use upper-case titles, and those of chapter 4 do not name the year; the driver deaths of each year's table 4.1.1 equal the yearbook series' (`validate.check_driver_tables`) |

Each edition of the series repeats every year from 1993. The 2025 edition revises 38 cells of the
2024 edition, all for 2024: 37 in the detail by vehicle and by age, where one or two victims move
between age bands and "No especifica" (15 cells of the `Vict_ED_*` sheets) and the `Bicicletas`
column of the driver and occupant sheets is lowered (22 cells, 16 of them in the 18 sheets the
study reads; drivers and passengers killed, 90 to 85), and the national deaths per 10,000
inhabitants (`Tasas_Acc_Vic`), from 0.38 to 0.37. No crash, death or injury total of any year, zone,
month or province changes, nor any `TOTAL` column.

From 2024 the `Bicicletas` column of the driver and occupant sheets (`Cond-Pasj_*`, `Cond_*`) leaves
out cyclists that the sheet's `TOTAL` counts, so the vehicle columns no longer add up to it: in 2025
by 4 deaths, 25 hospitalised and 143 not hospitalised among drivers and passengers, in 2024 by 5, 13
and 61. Each gap equals TABLA 2.2's cyclists less the series column. No column of the series names
those cyclists, in the workbook or in the series tables of the yearbook's PDF (cited below), which
fall short in the same way (table 17, of the drivers and passengers killed, by 5 deaths in 2024 and
4 in 2025). The PDF prints a column headed only "43", a vehicle code it does not label, in three
other tables of 2025: the drivers involved by infraction on interurban roads (table 53, 26 drivers)
and the vehicles involved on interurban and urban roads (tables 59 and 59.1, 27 and 158 vehicles),
whose counterparts in the yearbook's workbook (TABLA 6.1.I, 8.1.I and 8.1.U) count them as bicycles;
its table of the drivers involved on urban roads (54) leaves such drivers out of its columns and its
total, 157 fewer than TABLA 6.1.U. The archived 2024 workbook prints the same unlabelled column in
TABLA 8.3, the age of the motor vehicles involved (87 vehicles: 24 on interurban and 63 on urban
roads), and its totals include them; the 2025 workbook has no such column. An electrically assisted
bicycle is a plausible reading of the code, not a documented one, and the microdata dictionary lists
no vehicle codes. `validate.check_series_road_users` checks every year's columns against `TOTAL` and
passes a year only where the gap is exactly those cyclists, and records it. Cyclists are counted
from the microdata or TABLA 2.2, never from the series' bicycle column: in 2025, 79 cyclists were
killed, not the series' 75.

In the 2024 workbook the `Bicicleta` column of TABLA 4.1.1.I is too high by exactly the 5, 5 and 13
interurban drivers the series leaves out, as if it counted them twice: 69 killed, 356 hospitalised
and 2,020 not hospitalised, against 64, 351 and 2,007 in TABLA 2.2.I. Its vehicle columns therefore
exceed its `Total`. No result uses that column, and `io_tables.read_table_4_1_1` accepts this excess
and no other.

The yearbook's PDF is cited here and not archived, and no figure from it enters a result.

- DGT, Observatorio Nacional de Seguridad Vial, *Anuario estadístico de accidentes 2025*:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/Anuario-Estadistico-de-Accidentes/Anuario-Accidentes-2025_v_final.pdf>.
  Table 17, p. 112; table 53, p. 243; table 54, p. 244; tables 59 and 59.1, pp. 257-258.

From 2016 TABLA 6.1 counts fewer drivers than TABLA 4.2: 109 to 198 fewer a year on interurban roads
and 589 to 1,203 fewer in towns, at most 1.1% (in 2014 and 2015 the two are equal). At least half of
each gap is drivers of a vehicle of unknown type ("Se desconoce", "Sin especificar"), of whom 6.1
lists fewer; without them the two tables are at most 0.34% apart, taken as one sum, though a single
vehicle type can be further off. Neither table says why. `validate.check_driver_infractions` allows
1.5% in all and 0.5% without the vehicles of unknown type, and gives both gaps in its notes.

## Driver census and kilometre estimates

| File | Coverage | Content |
|---|---|---|
| `dgt/census/censo_conductores_<2023..2025>.txt` | 2023-2025 | pipe-delimited: province x sex x licence class x year of issue -> drivers. Each driver is counted once, under one class, so the file sums to the number of drivers. That class is not the highest the driver holds: the 2025 file puts 7,136,847 drivers under AM, while the 2025 tables count only 899,407 drivers without a B permit. DGT's specification of the file (cited below) does not say which class it is. It calls the year "Año del primer permiso", but the file counts fewer drivers by year than the tables, which date each driver by the earliest issue (586,496 against 684,341 for 2024 in the 2025 files). 2025 is UTF-8 with a byte-order mark; its year has no 2025 category although its total counts the drivers first licensed in 2025 (746,202 in the 2025 tables), and "Anterior_2014" grows by 360,359 on 2024. No result uses the class or the year |
| `dgt/census/censo_conductores_edad_<2023..2025>.txt` | 2023-2025 | province x sex x age band (15-17, 18-20, 21-24, then five-year bands to 70-74, "Más de 74", "Se desconoce") -> permits and licences by class, including `NUM_PERMISOS_B`. 2023 and 2024 are Latin-1, 2025 UTF-8 with a byte-order mark |
| `dgt/census/censo_tablas_<2014..2023>.xlsx`, `dgt/census/censo_tablas_2025.xlsx` | 2014-2023, 2025 | published census tables. They count drivers in their totals, by province and by age band, and permits only in the rows by class and year of issue from 2021 (`P_6_1_1_8` and its sheets for men and women). The study takes its drivers from both sources: licence holders by age from the tables of 2014-2023 (sheets by licence class x age band, for all, men and women), and from the text files from 2024. In 2023 and 2025, the years both cover, they agree within 1% in every age band for both sexes together (`census_age` in `validation.csv`; the women of 75 and over differ by 1.1%). From the 2025 workbook only the drivers by province (sheet `P_6_1_1_10`) and by age (`P_6_1_1_7` and its sheets for men and women) are read, to check the text files. The class rows give the holders of a car licence (B or a class that requires it) by sex and age in two layouts: for 2015-2020 a row for each combination of classes held, the rows adding up to `TOTAL`, read for 2018 (`io_exposure.car_licence_holders_from_tables`); from 2021 one block of rows per permit group, so that the holders are the census total less the row `Sin permiso grupo B`, read for 2021-2023 (in 2023 the same holders aged 18 and over as the text file). The 2014 tables put some combinations together as `Otras`. The 2024 workbook holds only province tables, which nothing reads, so it is not kept |
| `dgt/km_itv_2022/media_km_antiguedad_tipo_2022.xlsx` | 2022 | circulating fleet ("parque circulante": vehicles with an ITV, insurance, ownership-change, re-registration or fine record in the previous ten years) and mean annual km by vehicle type (7) and age band (5); multiplied, total vehicle-km by type. The means are the models' estimates for every vehicle (the 2022 report's table 11, "Valor Estimado"), not the version of that table in which observed inspection readings replace most of them. Heavy trucks and tractor units are one type |
| `dgt/km_itv_2024/km_medios_tipo_2024.xlsx` | 2022-2024 | table 6 of the 2024 release: mean annual km by category from DGT's three estimation exercises of 2022, 2023 and 2024, side by side (its 2022 row equals the 2022 release's means and its 2023 row the 2023 report's table 10; the 2024 exercise used a different method, below), and a 2024 detail sheet of vehicles and total km. It is kept for the check that the 2025 release repeats it unchanged (`validate.check_km_releases`) and for the 2024 detail sheet |
| `dgt/km_itv_2025/km_medios_tipo_2025.xlsx` | 2022-2025 | table 6 of the 2025 release: the mean annual km of the four exercises, 2022 to 2025, with a 2025 detail sheet of vehicles and total km |
| `dgt/km_itv_2025/km_vehiculos_km_2025.xlsx` | 2022-2025 | table 5 of the 2025 release: vehicle-km by category for the four exercises, in tens of millions (rounded to one decimal, but for 2023). It gives the 2023 total, 409.7 billion, for which the study holds no fleet, and the vehicle-km by category against which the vehicles page sets each year's crashes (`vehicles.ratios_by_exercise`) |
| `dgt/km_itv_2025/km_edad_propietario_2025.xlsx` | 2025 | vehicle category x age band of the **registered owner** (and a row for vehicles in a company's name) -> vehicles, total and mean annual km. Summed over the bands it falls short of the release's own fleet and kilometres per category by at most 0.12%; the reader allows 0.5%. The owner's age is not the driver's: there are about 0.24 cars per B-permit holder at 18-24 and about 1.1 at 75 and over |
| `dgt/km_itv_2025/km_servicio_2025.xlsx` | 2025 | vehicle category x class of service (private; public: taxi, car hire with and without driver, driving school...) -> vehicles, total and mean annual km; the national car-km total, less taxis and ride-hailing cars |
| `dgt/km_itv_2025/km_comunidades_2025.xlsx` | 2025 | table 9: mean annual km by category and the owner's autonomous community, with a 2025 detail sheet of vehicles and total km |

The 2023 and 2025 censuses are held both as text files and as published tables. In each year the two
have the same number of drivers, 27,914,572 in 2023 and 28,472,636 in 2025, but the same drivers
fall in slightly different age bands: above every age limit the text file has as many drivers as the
table or more, and it has the largest number more at 75 and over, 13,565 in 2023 (0.76%) and 14,570
in 2025 (0.75%). Neither source says why. `validate.check_census_age` passes a band only within 1%,
and only while the year's two totals are equal. The 2025 text file also equals the 2025 workbook's
drivers in every province (`validate.check_census`).

DGT's specification of the census text files by class is cited here and not archived.

- DGT, Observatorio Nacional de Seguridad Vial, *Interfaz de salida. Fichero de Censo de Conductores
  Anual: Clasificación por Clases y Antigüedad del Permiso*:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/matraba/Interfaz-de-Salida-Fichero-Censo-Conductores-Anual-por-Clases-y-Antigueedad-del-Permiso.pdf>.
  The content of each field, table 3, p. 7.

DGT has estimated the kilometres in four yearly exercises, and the 2025 release's tables 5 and 6
set their vehicle-kilometres and mean kilometres side by side ("los cuatro ejercicios de
estimación", 2025 report, p. 14). They are not one series:

- 2022 and 2023, by DGT's Observatorio Nacional de Seguridad Vial: models fitted to the odometer
  readings of several years of inspections (2020 and 2021 left out), and the models' estimate for
  every vehicle of the fleet. The 2023 exercise follows the approach of 2022 ("se sigue el enfoque
  metodológico del año anterior"), with the models refitted on a partly different set of inspection
  years and some variables changed in every category's model. Among the changes, the load replaces
  the maximum authorised mass in the van, truck, bus and tractor-unit models, the electric range is
  added to the moped and motorcycle models, and the environmental label to every model but the
  tractor units', the car's included (2023 report, p. 11, note 4, and tables 6 and 7, p. 12; the
  2022 report's table 7, p. 18).
- 2024, by Applus IDIADA for DGT: "una metodología distinta a la utilizada en la publicación del
  parque circulante de 2023". It uses the inspections of 2024 only, a new filter that drops records
  above the 99.5th percentile of any numeric variable and new model variables, and keeps each
  vehicle's observed 2024 reading where a valid one exists, with the model's estimate elsewhere. DGT
  says the changes produced differences in some values.
- 2025, by Applus IDIADA for DGT: "siguiendo la metodología introducida en la publicación del parque
  circulante de 2024", with the inspections of 2025 only and the observed reading kept where a valid
  one exists (2025 report, pp. 4 and 14). Where the 2024 models all had the same variables, each
  category's model now has its own (p. 12), so the model of every vehicle type but cars has other
  variables: the number of seats in every model but the car's, standing places in the bus model, the
  maximum authorised mass in the truck models, and the class of service kept only in the car, van,
  motorcycle and bus models. Only the car model keeps the 2024 list. Its filter is described as
  dropping records above the 99.5th or below the 0.5th percentile and filling missing values with
  the category mean (p. 7), and the report says it is the same filter as in 2024, which described
  only the upper cut; the minima of its own table 3 equal the fixed lower bounds, or lie just above
  them for buses and tractor units, which suggests the lower cut was not applied to the kilometres.
  Its claim of comparability is for the cleaned inspection statistics, not for the modelled
  kilometres.

A step to 2024, or from 2024 to 2025, therefore mixes any change in travel with a change of method,
and only 2022 to 2023 compares estimates made by the same approach. From 2024 to 2025 DGT's total
falls 1.0% while the Ministry's interurban traffic, partly estimated for 2025, rises 3.6% and road
fuel sold 2.6%. The 2025 release revises nothing: its tables 5 and 6 repeat the 2024 release's cells
for 2022-2024 exactly. `risk_trends.km_crosscheck` marks each step; its checks that table 6's 2022
row equals the 2022 release, and that table 5 equals each release's own figure for its own year,
show where the rows come from, not that the years compare. The same comparisons are checks that the
releases repeat one another (`validate.check_km_releases`, `validate.check_km_table_5`): table 6 of
the 2025 release against that of 2024 for 2022-2024, and table 5 against each release's own
vehicle-km, by category for 2024 and 2025 (the detail sheets) and for 2022 in total and for the five
types the 2022 workbook shares with it. That workbook puts heavy trucks and tractor units together,
and table 5's 2022 row counts a little more of the trucks' kilometres among the heavy ones than the
workbook does: 2,652.1 against 2,646.8 tens of millions of km for heavy trucks and tractor units,
and 2,664.5 against 2,669.8 for light trucks. So its trucks are checked only within the total. The
repository holds one of the 2022 release's two workbooks, table 6 of the 2024 release and five of
the 2025 release's seventeen tables. Table 5 gives the 2023 total (409.7 billion vehicle-km), which
no check covers: the study holds no release of the 2023 estimates, so that year's vehicle-km rest on
the 2025 release alone. The study holds no fleet for 2023 either, so the step from 2022 to 2023 is a
point value; until the 2025 release was added it was bounded with each category's fleet between its
2022 and 2024 counts, 401.6-414.4 billion, and the published total lies inside that bound. The study
uses the later exercises' kilometres in three places. The driver-age rates use the 2025 car
kilometres as a 2025 cross-section, never as a change from 2024. The vehicles page sets each year's
crashes against that year's vehicle-km by type in table 5, each year marked by its exercise's
method, and sets only 2023 against 2022; the 2024 and 2025 rows are shown on their own, as each
mixes any change in travel with a change of method. The long-run notes divide table 5's total for
each exercise by the road fuel sold that year (`risk_trends.km_crosscheck`) and compare the
kilometres per tonne from 2022 to 2023 only: the step to 2024 is given as one that cannot be told
apart from the change of method, and the step to 2025 is not compared.

DGT's reports on the four exercises are not archived. They describe the methods; the study takes no
figure from them.

- DGT, *Estimación de la distancia recorrida anualmente por el parque móvil para el año 2025*,
  prepared by Applus IDIADA, 2026:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/parque-de-vehiculos/KM-Parque-Movil-2025.pdf>.
  The 2024 method followed with new variables, p. 4; the filter, p. 7; each category's variables,
  pp. 11-12; observed readings and model estimates combined, and tables 5 and 6 as four exercises,
  pp. 14-15. Cited for the method and the definition of the kilometres (`risk_trends.KM_METHODS`).
- DGT, *Estimación de la distancia recorrida anualmente por el parque móvil para el año 2024*,
  prepared by Applus IDIADA, 2025:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/parque-de-vehiculos/KM_Estimados_Publicacion_Parque2024.pdf>.
  The change of method, p. 4; the new filter, p. 7; observed readings and model estimates combined,
  and table 6 as three exercises, p. 14.
- DGT, Observatorio Nacional de Seguridad Vial, *Estimación de la distancia recorrida anualmente por
  el parque móvil para el año 2023*:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/parque-de-vehiculos/Informe_KM_Recorridos_2023.pdf>.
  The approach of 2022 followed, p. 4; the variables changed, p. 11, note 4; each model's
  variables (table 6) and the years fitted (table 7), p. 12; table 10, p. 14; the vehicles each type
  counts, annex 1, p. 21, among them light quadricycles (L6e) with mopeds and heavy ones (L7e) with
  motorcycles.
- DGT, Observatorio Nacional de Seguridad Vial, *Estimación de la distancia recorrida anualmente por
  el parque móvil* (the 2022 exercise), `KM_Recorridos_ITV_Parque.pdf` in
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/Informes_tematicos/KM_ITV_2022.zip>.
  Each model's variables (table 7), p. 18; the years fitted, pp. 18-19; table 11, model estimates
  against observed readings, p. 24; the vehicles each type counts, annex 1, p. 36, quadricycles as
  in the 2023 report.

## Population, traffic and fuel

| File | Coverage | Content |
|---|---|---|
| `ine/ine_poblacion_provincias_edad_sexo.csv` | 1 January 2002 to 1 January 2026 | INE table 56947 extract: residents by province x five-year age group x sex, 1 January and 1 July; rebuilt by `scripts/fetch_ine.py` |
| `ine/ine_poblacion_edad_simple_sexo.csv` | 1 January 2002 to 1 January 2026 | INE table 56934 extract: residents of Spain by single year of age (0-104 and "105 y más", plus the overlapping aggregates "85 y más" and "100 y más") x sex; the single ages 100 to 104 and "105 y más" are blank up to and including 1 January 2012 in the source, and `exposure_risk/national.py` refuses a date with a blank; rebuilt by `scripts/fetch_ine.py --table single_age` |
| `cores/cores_consumos_pp.xlsx` | 1996-2026, monthly | CORES consumption of petroleum products in tonnes. The `Gasolinas` and `Gasoleos` sheets carry the automotive subtotals, whose sum is national road fuel, complete monthly from January 1996. Each subtotal is the sum of the product columns before it (biofuels included, checked to one part in a million) and each sheet gives the mass share of biofuel. It measures fuel sold, not distance |
| `transportes/peaje_trafico_total.xls` | 1990-2026, monthly | Boletín Estadístico Online: average daily intensity and vehicle-kilometres on the whole state toll-motorway network. The `LONGITUD` column records the network length in service, which falls as concessions expire, so the series is a traffic index, never a denominator. Two monthly cells are slips of the workbook: May 2012 repeats June 2012's vehicle-kilometres (1,362.75 million, where length, intensity and days give 1,281), and April 1996's average daily intensity, 17,685, does not fit that month's vehicle-kilometres, which give 15,545, the value the annual row agrees with. No result uses either |
| `transportes/carreteras_2025.pdf` | 2004-2025, annual | The road-traffic series of the yearbook *Los transportes y las infraestructuras 2025* (tables 1.2.13 to 1.2.17, published by the Dirección General de Carreteras on 4 December 2026; downloaded under its own name). Each edition repeats every year: of the years 2004-2023 it shares with the 2023 edition it replaced, this one revises 2021 alone, without a note saying why (`io_traffic.ROAD_TRAFFIC_REVISIONS`): the total by 1.3%, from 239,946 to 243,041 million vehicle-km (autovías and free motorways 125,971 to 128,712, multi-lane 15,554 to 15,593, conventional 84,859 to 85,173, toll motorways unchanged), and the share of heavy vehicles on conventional roads from 8.7% to 8.4% and on the whole network from 12.2% to 12.3%. Table 1.2.14: vehicle-kilometres and the share of heavy vehicles by type of road (toll motorways; autovías and free motorways; multi-lane; conventional) on the State, regional and provincial interurban networks, parsed by `io_traffic.read_road_traffic`, which requires the four types to add up to the published total to within 5 million vehicle-km (`io_traffic.ROAD_TRAFFIC_SUM_TOLERANCE`): the published 2009 row is 5 million short (249,366 against 249,371) in both editions, and no other year is more than 1 million apart. Comparable from 2008 (new road inventory). Interurban roads run by municipalities and other bodies, which the Ministry estimates may carry 10% of all traffic, are not included, and 6.3%-8.9% of interurban deaths in the crash microdata (2016-2025) are on roads of municipal, other or unspecified owners, the owner of a numbered Catalan or Basque road being read from its name (`dgt_coding.on_measured_network`) and the 2025 deaths recorded with placeholders left out. The 2025 figures are partly estimated. The regional and provincial networks keep their 2024 lengths (table 1.2.14, note 1), and the 2025 traffic of the administrations that sent no counts is estimated (table 1.2.15): that of the provincial council of Álava and the regions of Andalusia, Aragon, Cantabria, Catalonia and La Rioja is extrapolated with the regions' growth from 2024 to 2025 (note 3), as are the latest counts of three Balearic island councils, Formentera's and Menorca's of 2024 and Mallorca's of 2023 (note 7), and that of other provincial councils is estimated from the growth of the councils that sent counts or from a curve fitted to the counts received (notes 4 and 5). Earlier years were estimated the same way in the editions that first gave them, `carreteras_2022.pdf`, `carreteras_2023.pdf` and `carreteras_2024.pdf` under the same address (<https://www.transportes.gob.es/recursos_mfom/comodin/recursos/carreteras_2024.pdf>, consulted on 25 December 2026 and not archived): lengths of the year before, and no counts received from La Rioja for 2022, from Cantabria and Catalonia for 2023, and from Álava, Andalusia, Cantabria, Catalonia, La Rioja and Navarre for 2024 (table 1.2.15, note 3). The 2025 edition repeats the totals those editions gave for 2022, 2023 and 2024 (`io_traffic.ROAD_TRAFFIC_ESTIMATED_YEARS`) |
| `transportes/movilia_2006.xls` | 2006 | MOVILIA 2006 daily-mobility tables, of which the code reads residents by province (table 9) and trips by main mode on an average working day and an average weekend day, by province (table 61) and by sex and age (table 64); the mode is "coche o moto", with no driver/passenger split |
| `transportes/movilia_2007.xls` | 2007 | MOVILIA 2007 long-distance tables, of which the code reads journeys over 50 km by sex, age and main mode (table 13); journeys of drivers and passengers, not kilometres |

## Regional crash microdata (`catalonia/`, `barcelona/2025/`)

The regional files arrived under generic download names, kept in the manifest's `downloaded_as`
column, and were filed under the descriptive names below. `src/dgt_stats/microdata/sources.py`
names the file each table is read from. No record of one is linked to a record of another or of
the DGT microdata; each meets DGT's records only in totals, the Catalan file by province and year
and the Barcelona tables by month.

| File (downloaded as) | Coverage | Content |
|---|---|---|
| `catalonia/accidents_morts_ferits_greus_catalunya_2010_2023.csv` (`export.csv`) | 2010-2023, Catalonia | one row per crash with at least one death or serious injury, with place, road, conditions, victims and units involved; no slight-injury crashes and no identifier |
| `barcelona/2025/accidents_gu_bcn_2025.csv` (`download.csv`) | 2025, Barcelona city | one row per crash the Guàrdia Urbana attended: place, time, victim counts by severity, vehicles involved and the cause recorded for a pedestrian, blank when none was |
| `barcelona/2025/accidents_persones_gu_bcn_2025.csv` (`download(1).csv`) | 2025 | the people the police recorded (drivers, passengers, pedestrians, injured or not) with age, sex, role, vehicle type and victimisation |
| `barcelona/2025/accidents_vehicles_gu_bcn_2025.csv` (`download(2).csv`) | 2025 | vehicle records (type, make, model, colour, licence class and age of licence); not shown to be one row per vehicle and with no vehicle key, so its rows are only counted, never read as vehicles |
| `barcelona/2025/accidents_causes_mediates_gu_bcn_2025.csv` (`download(3).csv`) | 2025 | mediate causes recorded for each crash (alcohol, speed, drugs, road surface, signals, weather, objects or animals); a single blank row means none was recorded |
| `barcelona/2025/accidents_causa_conductor_gu_bcn_2025.csv` (`download(4).csv`) | 2025 | driver-related causes recorded for each crash, with no key to the person or vehicle concerned |
| `barcelona/2025/accidents_tipus_gu_bcn_2025.csv` (`download(5).csv`) | 2025 | the type of each crash (collision, run-over, fall...), one row per crash; "Encalç", the Catalan file's term for a rear-end collision, marks mostly serious crashes |

The Catalan file holds no slight-injury crashes, so it describes severity among serious crashes,
not crash frequency; its speed field is the road's limit, not a driving speed. Its road-type field
(`D_TIPUS_VIA`) codes motorways (`Autopista`) and dual carriageways (`Autovia`) as such almost only
in 2013-2015: 204 of its 224 motorway crashes and 414 of its 496 dual-carriageway crashes are from
those years. In the other years crashes on the same roads are coded `Carretera convencional`: the
AP-7 is a motorway in 108 of its 108 crashes of 2013-2015 and a conventional road in 413 of its 422
crashes of the other years (`cat_road_type_by_year`, `cat_road_type_by_road`). Compare road types
only within 2013-2015; the zone fields (`zona`, `D_SUBZONA`) do not change with it.

The same file codes the road surface (`D_SUPERFICIE`) and the lighting (`D_LLUMINOSITAT`)
unreliably, and in ways that change from one year to another (`sev_condition_coding`). Of its
interurban crashes in rain, 2 of 134 in 2010-2011 and 462 of 503 in 2012-2023 are coded as on a dry
surface (`Sec i net`). Of its crashes between 01:00 and 04:59, dark all year, 154 of 1,027 are coded
as in daylight. Of its night crashes on Barcelona city's lit streets, none is coded as poorly lit up
to 2016, 65 of 84 in 2017 and all but one since. Neither field is a reliable record of the
conditions at the crash. The Catalan severity model reads both, and is refitted without them as a
check ([`SEVERITY_MODEL.md`](SEVERITY_MODEL.md)).

The Barcelona tables are set beside DGT's records of the city, municipality `08019` in
`COD_MUNICIPIO`, in totals by month, each source under its own definitions (`bcn_vs_dgt_month`,
written by `microdata.crosssource.barcelona_vs_dgt`). The field descriptions on Open Data BCN name
the crash table's counts and no more ("Nombre de morts", "Número de lesionats greus", "Número de
víctimes implicades"); the person table's categories and the checks of `mq_bcn_count_semantics` show
what they hold. `Numero_morts` counts the deaths within 24 hours; `Numero_lesionats_greus` the
people in hospital for more than 24 hours and those who died after the first 24 hours ("Mort
(després de 24h posteriors accident)", which states no upper limit); and `Numero_lesionats_lleus`
the slight injuries, among them the people who refused medical care ("Ferit lleu: Rebutja
assistència sanitària"). DGT's records count at 24 hours and at 30 days. DGT's definition (Orden
INT/2223/2014, annex II.B, 1.c) counts an injured person who was not in hospital for more than 24
hours only if "atendido por los servicios sanitarios correspondientes". In 2025 the force's crashes
with a victim number 6,851, of the 7,741 it attended, and DGT's records with a victim within 24
hours 6,827; the victims 8,636 and 8,622; the seriously injured 249 and the people in hospital for
more than 24 hours 251; the deaths within 24 hours 11 and 13, and DGT's within 30 days 19. Month by
month the crashes differ by at most 15, except in July (689 against 619). The force counts as
slightly injured 762 people who refused medical care, the only casualties its person table records
in 459 crashes, yet DGT's records hold 8,358 injured people who were not in hospital for more than
24 hours against the force's 8,376 slightly injured: either DGT's records count those people too,
or they hold about as many other casualties that the force's file lacks, or some of each. Close
totals are not agreement of the records, and no crash is matched.

## Working-day mobility survey (`emef/`)

Public-use microdata of the EMEF (Enquesta de mobilitat en dia feiner), the annual survey of the
working-day (Monday to Friday, not a public holiday) mobility of residents aged 16 and over. The
editions of 2014-2018 cover the area of the ATM's integrated fare system (STI), extended to the
Berguedà in 2017 and 2018; those since 2019 cover the province of Barcelona, the ATM's planning
area. Non-residents' trips, weekends and holidays are outside its scope, and the trips of people who
make eight or more work trips a day (drivers, couriers, sales staff) are excluded apart from their
journey to work. Every year has a respondent file with one row per respondent, those who made no
trip on the reference day included, and a trip file whose `ID` values all appear in the respondent
file.

| File (downloaded as) | Coverage | Content |
|---|---|---|
| `emef/<year>/emef_<year>_trips.csv` (`Microdades_OMC_Despl_EMEF<year>.csv` for 2014-2017, 2024 and 2025; `Microdades Ús públic_EMEF<year>_Desplaçaments.csv` for 2018-2023, 2021's with ` (1)` before the extension) | 2014-2025 | one row per trip on the reference day, keyed by respondent `ID` and trip order `ORDRE`; from 2025 also the straight-line distance itself (`DISTANCIA`, metres), which only checks the distance model (`emef_band_validation`) |
| `emef/<year>/emef_<year>_persons.csv` (`..._Indivi_...` or `..._Individus.csv` for 2014-2017, 2021, 2022, 2024 and 2025, 2022's with ` (1)` before the extension; `..._Opinió.csv` for 2018-2020 and 2023) | 2014-2025 | one row per respondent, with sex, age group, residence and the weights `PESAIX` (expansion) and `PESMOS` (sample) |
| `emef/<year>/emef_<year>_dictionary.xlsx` | one per year | variable list, record layout and value labels of both files |
| `emef/2024/emef_2024_executive_summary.pdf` (`emef_2024_resum_executiu.pdf`, from recam.amb.cat) | 2024 | the executive summary: its technical sheet (sampling, calibration, the 2024 sample), the 2019-2024 universes (`emef/variables.py`), the published results the microdata reproduce (`emef/ingest.py`) and the published distance benchmarks the trip-distance estimates are checked against (`emef/distance.py`); `tests/test_emef.py` checks the typed values against it |
| `emef/2025/emef_2025_executive_summary.pdf` (`EMEF_2025_Resum_Executiu.pdf`, from omc.cat) | 2025 | the executive summary (April 2026): its technical sheet (page 78: the 2025 sample and the fieldwork dates, 25 April to 30 June and 30 September to 18 November 2025 with re-calls, typed into `exposure_risk/coverage.py`) and the published results the microdata reproduce (`emef/ingest.py`: trips by sex and main mode, straight-line distances by band, car-driving frequency by area); `tests/test_emef.py` checks the sample and the published results against it, and `tests/test_exposure_risk.py` the fieldwork dates |
| `emef/docs/emef_technical_document_2025.pdf` (`EMEF25_doc tècnic estadístic_maig2026.pdf`, Institut Metròpoli for the ATM, May 2026) | 2003-2025 | Table 1 (pages 3-4): each edition's territorial scope, universe and theoretical and final sample, the source of every universe and sample the respondent files must reproduce (`emef/variables.py`, checked against the document by `tests/test_emef.py`) |
| `emef/docs/emef_methodology_2003_2018.pdf` (`EMEF_2019_Informe_Metodologia_EMEF_2003-2018.pdf`, IERMB, July 2020) | 2003-2018 | Table 4 (page 17): the universe and final sample of 2014-2018, which the respondent files must reproduce (`emef/variables.py`, checked against the report by `tests/test_emef.py`); Table 5 (page 19): the sampling strata by year, with 65-74 and 75 and over separate from 2008 to 2016, and its note 5 on the difficulty of obtaining responses at 75 and over |
| `idescat/idescat_census_2024_activity_release.html` (Idescat release of 8 July 2026) | 1 January 2024, Catalonia | the census count of employed people aged 65 and over in Catalonia (67,143), typed into `emef/exposure.py` to benchmark the survey's employed share at 65 and over |

The public files merge 65-74 and 75 and over; no age group finer than 65 and over exists in them.

## Madrid household survey (`crtm/edm2018/`)

| File | Coverage | Content |
|---|---|---|
| `edm2018_individuos.csv` | 2018 | every respondent: household and person id, sex, exact age, licence, activity, reference weekday (Monday-Thursday), reason for not travelling, person weight |
| `edm2018_viajes_conductor.csv` | 2018 | every trip whose main mode is car driver (private, company or rental car), with its distance, a straight line from origin to destination, and trip weight |

Extracts of the CRTM's `EDM2018INDIVIDUOS.xlsx` and `EDM2018VIAJES.xlsx` written by
`scripts/fetch_edm.py`.

## Thematic report (`dgt/reports/`)

`dgt_factor_velocidad_2023.pdf` covers 2014-2023 without Catalonia and the Basque Country. Sixty-one
of its sixty-four tables (all but the three year-on-year variation tables) are transcribed by
`io_reports.py`, without the fatality-index row of the three tables of totals. Its scope totals are
reconciled against the microdata by year and zone (`speed_report_scope` in `validation.csv`), not by
road type. Two of its breakdowns are republished by year: the injury crashes with each factor
recorded, by zone, for four of its five factors (`factor_shares.csv`), and the crashes and deaths
with speed recorded, by road type, the interurban road types from 2016 only (`speed_severity.csv`).
Its tables by hour and day of the week are published only as statistics for each zone, not cell by
cell (`speed_time_of_week.csv`); its other breakdowns are not republished.

A note under the report's tables of factors (pp. 10-12) says what counts as an illegal manoeuvre;
the report defines none of its other factors. DGT's other reports, listed below, define three of
them. They are cited for these definitions only: they are not archived and no figure from them
enters a result.

- **Speed**: officers marked a speed infraction as an influence on the crash and its severity, or
  named inappropriate speed as a determining factor. Either way it is the officer's opinion (2018
  annual report, p. 64, note 2, which adds that before 2014 only the second could be recorded).
- **Distraction**: officers recorded a circumstance such as using a telephone, a hands-free set, a
  navigator, or a radio, video or headphones; smoking; doing something else while driving; dealing
  with the occupants; an earlier accident; looking at the surroundings; or being lost in thought
  (the report opens its list with "Entre ellas se incluyen", "among them are"), or named distracted
  or inattentive driving as a factor (distraction report, p. 50).
- **Alcohol**: every driver involved was tested and at least one tested positive. A crash with an
  untested driver is never counted, so the share of crashes with alcohol recorded moves with testing
  as well as with drinking (the note under the table of factors in every annual report from 2018 to
  2025, for example 2018, p. 64, and 2023, p. 72).

The annual reports for 2018 to 2023 give the same numbers of crashes with speed, distraction and
alcohol recorded as the speed report does for each of those years, so the definitions hold for its
series there; the reports for 2014 to 2017 were not checked.

The speed series stop in 2023 with that report. DGT's annual reports for 2024 and 2025 give
consolidated 30-day counts, for the same regions and on all roads together, of the crashes with
speed, distraction and alcohol recorded (Table 50, p. 122 and p. 114), and the share of interurban
crashes with each factor in whole per cent (for alcohol, of the crashes whose drivers were all
tested; Gráfico 86, p. 123 and p. 115). DGT's erratum to the 2024 report corrects the crashes with
alcohol of its Table 50 from 3,609 to 3,630. The reports give the fatal crashes among them, not the
deaths, and no split by type of road, so they extend neither the ratios nor the shares by kind of
road. They are cited as context only: they are not archived and no figure from them enters a
result.

DGT's provisional report on conventional roads for 2025 is cited as context only too. Its Table 10
gives the deaths on conventional roads outside Catalonia and the Basque Country, at 24 hours, by the
speed infraction recorded, and for 2025 it lists the infraction of many of them as pending
confirmation ("Pendiente de confirmación"), a category with no deaths in the earlier years it shows
(2016, 2019 and 2024), while its "Se desconoce" (unknown) category holds deaths in each of those
years and none in 2025. The 2025 split is therefore not comparable with the earlier years', and the
series are not extended with it (`factors.py`, `PROVISIONAL_SPEED_YEAR`).

- DGT, Observatorio Nacional de Seguridad Vial, *Las principales cifras de la Siniestralidad Vial.
  España 2018*:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/Images/notas-de-prensa/2020/no-valen-excusas-el-cinturon-es-un-seguro-de-vida/Las-principales-cifras-de-la-Siniestralidad-Vial-Espana-2018.pdf>.
  Definitions of the alcohol and speed counts, p. 64.
- DGT, Observatorio Nacional de Seguridad Vial, *Informe temático: El impacto de las distracciones
  en la siniestralidad vial*, 20 March 2025:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/parque-de-vehiculos/INF_TEMA_6_Distracciones_v6_FINAL.pdf>.
  Definition of distraction, p. 50.
- DGT, Observatorio Nacional de Seguridad Vial, *Principales cifras de la siniestralidad vial. Año
  2024*, 24 October 2025:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/Principales_Cifras_Siniestralidad/INF_ANUAL_2024_v4_FINAL.pdf>.
  Table 50, p. 122; Gráfico 86, p. 123. Its erratum, *Fe de erratas – Tablas actualizadas*, first
  edition, 2026:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/Principales_Cifras_Siniestralidad/FE-DE-ERRATAS-CORRECCION-DROGAS-Y-F-CONCURRENTES_v1.pdf>.
- DGT, Observatorio Nacional de Seguridad Vial, *Principales cifras de la siniestralidad vial 2025*,
  October 2026:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/Principales_Cifras_Siniestralidad/INF_ANUAL_2025_v2_FINAL.pdf>.
  Table 50, p. 114; Gráfico 86, p. 115.
- DGT, Observatorio Nacional de Seguridad Vial, *Informe rápido: siniestralidad en carreteras
  convencionales (v10). Vías interurbanas (datos provisionales a 24 horas, 2025)*, December 2026:
  <https://www.dgt.es/export/sites/web-DGT/.galleries/downloads/dgt-en-cifras/publicaciones/informes_siniestralidad/INF_RAPIDO_2_Convencionales_v10_FINAL.pdf>.
  Table 10, p. 20.

## Not available

- National vehicle-level and person-level crash records (driver age and sex, alcohol and drug
  tests, speed, seat belt, helmet): DGT does not publish them for download; a request to DGT's
  Observatorio Nacional de Seguridad Vial would be needed. The Catalan file has no person or
  vehicle rows; the Barcelona person table covers one city in 2025 and its vehicle records have no
  vehicle key.
- Road geometry, traffic volumes and section-level speeds; crash coordinates in the national
  records (the Barcelona crash table has them, the Catalan file gives road and kilometre point);
  casualties by the speed limit of the road in the national records.
- Calendar days in the DGT microdata, which give the month and the day of the week only. The yearly
  tables from 2020 count Spain's crashes, victims and deaths by calendar date (TABLA 3.3), with no
  zone, province or road, and the study does not read them; campaign and policy evaluation by
  place is possible by month only.
- Vehicle-kilometres by vehicle type before 2022, and monthly vehicle-kilometres on all Spanish
  roads. The two monthly series are proxies with known limits: CORES measures fuel sold, not
  distance, and its petrol/diesel mix shifts over the 2000s; the toll-motorway series measures
  distance directly but on a network whose length changes as concessions expire. The Ministry's
  annual table 1.2.14 covers interurban kilometres only, without the roads of municipalities and
  other bodies, and splits them into heavy vehicles and the rest.
- Distance driven by the driver's age for Spain as a whole. It is estimated from the microdata of
  two regional travel surveys: the EMEF for the Barcelona area (working days, age groups ending at
  65+, distances in bands) and EDM2018 for Madrid (Monday to Thursday, exact age, straight-line
  distances). MOVILIA counts trips and travel time, not kilometres, and does not separate drivers
  from passengers.
- Car-driving distance at 75 and over in the EMEF: the public files merge 65-74 and 75+.
- Catalan crash records after 2023: the open file ends in 2023, and the Servei Català de Trànsit's
  yearbook for 2025 is a report whose PDF reserves all rights (see Providers).
