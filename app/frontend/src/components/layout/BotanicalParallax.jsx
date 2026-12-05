import { useLocation } from 'react-router-dom';
import melatiImg from '../../assets/melati.png';
import { useGlobalParallax } from '../../hooks/useParallaxScroll.js';

// Penggerak parallax global sekaligus lapisan bunga melati Depth-of-Field untuk halaman dalam
export default function BotanicalParallax() {
  const { pathname } = useLocation();
  useGlobalParallax(pathname);

  // Beranda (/) merender lapisan melati DoF tersendiri di tiap babak Hero, Discover, dan Workspace
  if (pathname === '/') {
    return null;
  }

  return (
    <div className="parallax-stage" aria-hidden="true">
      <div className="parallax-aura" />

      <img
        src={melatiImg}
        alt=""
        className="parallax-bloom bloom-tr"
        draggable={false}
        decoding="async"
      />
      <img
        src={melatiImg}
        alt=""
        className="parallax-bloom bloom-ml"
        draggable={false}
        decoding="async"
      />
      <img
        src={melatiImg}
        alt=""
        className="parallax-bloom bloom-br"
        draggable={false}
        decoding="async"
      />
      <img
        src={melatiImg}
        alt=""
        className="parallax-bloom bloom-bl"
        draggable={false}
        decoding="async"
      />
    </div>
  );
}
