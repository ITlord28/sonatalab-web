import React, { createContext, useContext, useEffect, useState } from 'react';
import { vi, type Translations } from './vi';
import { en } from './en';

export type Lang = 'vi' | 'en';

interface I18nCtx {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: Translations;
}

const Context = createContext<I18nCtx>({ lang: 'vi', setLang: () => {}, t: vi });

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<Lang>(() => {
    const saved = localStorage.getItem('sonatalab_lang');
    return saved === 'en' ? 'en' : 'vi';
  });

  const setLang = (l: Lang) => {
    setLangState(l);
    localStorage.setItem('sonatalab_lang', l);
  };

  useEffect(() => {
    document.documentElement.lang = lang;
  }, [lang]);

  return (
    <Context.Provider value={{ lang, setLang, t: lang === 'en' ? en : vi }}>
      {children}
    </Context.Provider>
  );
};

export function useI18n() {
  return useContext(Context);
}
