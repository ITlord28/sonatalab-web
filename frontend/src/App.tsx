import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { OnePageStudio } from './pages/OnePageStudio';
import { InstrumentModal } from './components/InstrumentModal';
import { CatalogModal } from './components/CatalogModal';
import { fetchInstruments } from './lib/api';
import type { InstrumentProfile } from './lib/types';

export default function App() {
  const [instruments, setInstruments] = useState<InstrumentProfile[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [externalSample, setExternalSample] = useState<{
    clsId: string;
    filename: string;
    url: string;
    seq: number;
  } | null>(null);

  useEffect(() => {
    fetchInstruments().then(setInstruments).catch(() => {});
  }, []);

  const selectedInstrument = instruments.find((i) => i.id === selectedId) ?? null;

  return (
    <>
      <Navbar onOpenCatalog={() => setCatalogOpen(true)} />
      <OnePageStudio
        instruments={instruments}
        onSelectInstrument={(id) => setSelectedId(id)}
        externalSample={externalSample}
      />
      <InstrumentModal
        instrument={selectedInstrument}
        onClose={() => setSelectedId(null)}
        onUseSample={(clsId, filename, url) =>
          setExternalSample((prev) => ({ clsId, filename, url, seq: (prev?.seq ?? 0) + 1 }))
        }
      />
      <CatalogModal
        open={catalogOpen}
        instruments={instruments}
        onClose={() => setCatalogOpen(false)}
        onSelectInstrument={(id) => setSelectedId(id)}
      />
    </>
  );
}
