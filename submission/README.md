# FreightOS submission

Start with **FreightOS-final-report.pdf** in the package root. Pages 1 to 4 present the browser pass, page 5 covers the architecture defense and page 6 is the rehearsal guide.

Open **submission/Replay.html** in a browser for an offline view of the recorded clearance failure. Use Previous to see the lead train depart, Next to return to the violation, and Play to follow the run. This view reads the embedded response and focuses on the affected pair. The screenshots in evidence show the full dashboard.

From the extracted package root run `python submission/verify_evidence.py` to check the replay digest, audit records and run IDs. This uses only the Python standard library. The browser acceptance runner requires the full FreightOS repository and the dependencies described in the rehearsal guide. The package contains the report and acceptance evidence, including the test source, and omits local environments and unrelated logs.
