import React, { useState } from 'react';
import { Route, Routes } from 'react-router-dom';
import { Navbar } from './components/Navbar';
import { GlossaryDrawer } from './components/GlossaryDrawer';
import { Home } from './pages/Home';
import { Analyze } from './pages/Analyze';
import { Instruments } from './pages/Instruments';
import { InstrumentDetail } from './pages/InstrumentDetail';
import { About } from './pages/About';

export default function App() {
  const [glossaryOpen, setGlossaryOpen] = useState(false);

  return (
    <>
      <Navbar onOpenGlossary={() => setGlossaryOpen(true)} />
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/analyze" element={<Analyze onOpenGlossary={() => setGlossaryOpen(true)} />} />
        <Route path="/instruments" element={<Instruments />} />
        <Route path="/instruments/:id" element={<InstrumentDetail />} />
        <Route path="/about" element={<About />} />
      </Routes>
      <GlossaryDrawer open={glossaryOpen} onClose={() => setGlossaryOpen(false)} />
    </>
  );
}
