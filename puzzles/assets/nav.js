// The phone menu in the site navigation.
export function initNav(doc = document) {
  const toggle = doc.querySelector('.site-toggle');
  const links = doc.getElementById('site-links');
  const root = doc.documentElement;
  if (!toggle || !links) return;
  const isOpen = () => root.classList.contains('site-open');
  const set = (open) => {
    root.classList.toggle('site-open', open);
    toggle.setAttribute('aria-expanded', String(open));
  };
  toggle.addEventListener('click', () => set(!isOpen()));
  doc.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isOpen()) {
      set(false);
      toggle.focus();
    }
  });
  doc.addEventListener('click', (e) => {
    if (isOpen() && !links.contains(e.target) && !toggle.contains(e.target)) set(false);
  });
}
