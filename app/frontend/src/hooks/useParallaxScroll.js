import { useEffect } from 'react';

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

/**
 * Menulis CSS custom properties `--scroll-y` dan `--scroll-progress` pada root dokumen
 * menggunakan interpolasi requestAnimationFrame tanpa memicu re-render React.
 */
export function useGlobalParallax(pathname) {
  useEffect(() => {
    const rootStyle = document.documentElement.style;

    if (prefersReducedMotion()) {
      rootStyle.setProperty('--scroll-y', '0');
      rootStyle.setProperty('--scroll-progress', '0');
      return undefined;
    }

    let targetY = window.scrollY || 0;
    let currentY = targetY;
    let rafId = null;

    const writeVars = (y) => {
      const maxScroll = Math.max(
        1,
        document.documentElement.scrollHeight - window.innerHeight
      );
      const progress = Math.min(1, Math.max(0, y / maxScroll));
      rootStyle.setProperty('--scroll-y', y.toFixed(2));
      rootStyle.setProperty('--scroll-progress', progress.toFixed(4));
    };

    const tick = () => {
      const diff = targetY - currentY;
      if (Math.abs(diff) < 0.25) {
        currentY = targetY;
        writeVars(currentY);
        rafId = null;
        return;
      }
      currentY += diff * 0.12;
      writeVars(currentY);
      rafId = window.requestAnimationFrame(tick);
    };

    const scheduleTick = () => {
      targetY = window.scrollY || 0;
      if (rafId === null) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    writeVars(currentY);
    window.addEventListener('scroll', scheduleTick, { passive: true });
    window.addEventListener('resize', scheduleTick, { passive: true });

    return () => {
      window.removeEventListener('scroll', scheduleTick);
      window.removeEventListener('resize', scheduleTick);
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, [pathname]);
}

/**
 * Menghitung posisi relatif elemen terhadap tengah viewport (`--el-progress` dalam [-1.2, 1.2])
 * untuk efek kedalaman parallax lokal pada bagian showcase.
 */
export function useElementParallax(ref) {
  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;

    if (prefersReducedMotion()) {
      el.style.setProperty('--el-progress', '0');
      return undefined;
    }

    const computeTarget = () => {
      const node = ref.current;
      if (!node) return 0;
      const rect = node.getBoundingClientRect();
      const vh = window.innerHeight || 1;
      const elementCenter = rect.top + rect.height * 0.5;
      const normalized = (vh * 0.5 - elementCenter) / (vh * 0.65);
      return Math.max(-1.2, Math.min(1.2, normalized));
    };

    let targetProgress = computeTarget();
    let currentProgress = targetProgress;
    let rafId = null;

    const writeProgress = (val) => {
      if (ref.current) {
        ref.current.style.setProperty('--el-progress', val.toFixed(4));
      }
    };

    const tick = () => {
      const diff = targetProgress - currentProgress;
      if (Math.abs(diff) < 0.002) {
        currentProgress = targetProgress;
        writeProgress(currentProgress);
        rafId = null;
        return;
      }
      currentProgress += diff * 0.12;
      writeProgress(currentProgress);
      rafId = window.requestAnimationFrame(tick);
    };

    const scheduleTick = () => {
      targetProgress = computeTarget();
      if (rafId === null) {
        rafId = window.requestAnimationFrame(tick);
      }
    };

    writeProgress(currentProgress);
    window.addEventListener('scroll', scheduleTick, { passive: true });
    window.addEventListener('resize', scheduleTick, { passive: true });

    return () => {
      window.removeEventListener('scroll', scheduleTick);
      window.removeEventListener('resize', scheduleTick);
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, [ref]);
}
