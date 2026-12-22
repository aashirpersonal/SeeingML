// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { memo, useId } from 'react';
import './PartArt.css';

const bounds = {
  gpu: '0 0 300 122',
  cpu: '0 0 128 128',
  ram: '0 0 190 70',
  storage: '0 0 162 60',
  unified: '0 0 172 126',
};

interface PartArtProps {
  kind: keyof typeof bounds;
  installed: boolean;
  className?: string;
}

// Use one path for a whole row of pins. A bench can contain eight GPUs.
function pins(x: number, y: number, count: number, pitch: number, length: number) {
  return Array.from(
    { length: count },
    (_, i) => 'M' + (x + i * pitch) + ' ' + y + 'v' + length,
  ).join('');
}

const fanBlades = Array.from({ length: 11 }, (_, i) => (
  <path
    key={i}
    transform={`rotate(${(i * 360) / 11})`}
    d="M-6-12C-7-22-1-32 8-38Q16-37 21-32C9-29 5-20 1-12Z"
  />
));

function Fan({ face, rim }: { face: string; rim: string }) {
  return (
    <>
      <circle r="47" stroke="var(--part-edge)" fill="var(--part-dark)" />
      <circle r="43.5" stroke={rim} strokeWidth="2.5" />
      <g className="part-rotor" fill={face} stroke="var(--part-line)" strokeWidth=".85">
        {fanBlades}
      </g>
      <circle r="14.5" fill="var(--part-dark)" stroke="var(--part-edge)" />
      <circle r="11.5" fill={rim} />
      <circle r="8" fill="var(--part-hub)" stroke="var(--part-line)" />
      <circle r="4" stroke="var(--part-light)" strokeWidth="1.5" strokeDasharray="17 8" />
    </>
  );
}

interface Metals {
  face: string;
  rim: string;
}

function GraphicsCard({ face, rim }: Metals) {
  return (
    <>
      {/* I/O bracket and keyed PCIe connector */}
      <path d="M2 3H12V112L9 118H6V10H2Z" fill={rim} stroke="var(--part-edge)" />
      <path
        d="M6 25H2V43H6M6 65H2V76H6M6 83H2V94H6M12 33H19V80H12"
        fill={face}
        stroke="var(--part-edge)"
      />
      <path
        d="M36 101H207V111H192L187 120H77V113H73V120H36Z"
        fill="var(--part-dark)"
        stroke="var(--part-edge)"
      />
      <path
        d={pins(39, 111, 11, 3, 8) + pins(80, 111, 36, 3, 8)}
        strokeWidth="2"
        stroke="var(--part-gold)"
      />
      <path d="M41 8V3H110V8M197 8V3H241V8" fill="var(--part-dark)" stroke="var(--part-line)" />
      <path d="M17 21L31 7H275L297 29V88L278 107H33L17 91Z" className="part-contour" fill={face} />
      <path
        d="M20 31L40 11H112L145 45V69L112 102H42L20 80ZM294 31L274 11H193L160 45V69L193 102H272L294 80Z"
        fill="var(--part-dark)"
        stroke="var(--part-line)"
      />
      <path
        d={
          pins(26, 29, 4, 3, 54) +
          pins(134, 45, 3, 3, 24) +
          pins(164, 45, 3, 3, 24) +
          pins(275, 29, 5, 3, 54)
        }
        stroke="var(--part-fins)"
        strokeWidth="1.5"
      />
      <path
        d="M116 10L144 38H161L189 10ZM116 104L144 76H161L189 104Z"
        fill="var(--part-hub)"
        stroke="var(--part-line)"
      />
      <path
        d="M17 26L33 10H110L143 43H162L195 10H274L295 31M17 88L33 104H110L143 71H162L195 104H274L295 83"
        stroke={rim}
        strokeWidth="2"
      />
      <path d="M122 12L145 35H160L183 12L172 13L157 28H148L133 13Z" fill="var(--part-facet)" />
      <path
        d="M118 96L142 72M187 96L163 72M28 96L21 89M287 92L293 86M27 19L35 11M285 21L277 13"
        stroke="var(--part-light)"
        strokeWidth="2.5"
      />
      <path
        d="M145 63L150 51M151 63L156 51M157 63L162 51"
        stroke="var(--part-light)"
        strokeWidth="3"
      />
      <g transform="translate(83 57)">
        <Fan face={face} rim={rim} />
      </g>
      <g transform="translate(222 57)">
        <Fan face={face} rim={rim} />
      </g>
      {[
        [28, 21],
        [28, 93],
        [281, 24],
        [281, 90],
        [153, 15],
        [153, 98],
      ].map(([x, y]) => (
        <circle
          key={x + '-' + y}
          cx={x}
          cy={y}
          r="2.3"
          fill="var(--part-dark)"
          stroke="var(--part-line)"
        />
      ))}
    </>
  );
}

function Processor({ face, rim }: Metals) {
  return (
    <>
      <path
        className="part-contour"
        fill="var(--part-substrate)"
        d="M3 14L14 3H120Q125 3 125 8V120Q125 125 120 125H8Q3 125 3 120Z"
      />
      {[0, 90, 180, 270].map((angle) => (
        <g key={angle} transform={`rotate(${angle} 64 64)`}>
          <path d={pins(19, 6, 31, 3, 5)} stroke="var(--part-gold)" strokeWidth="1.7" />
          <path d="M23 17V14H38V17M85 16L88 13H103L106 16M57 19H70" stroke="var(--part-line)" />
          <path d="M47 15H53M74 15H80" stroke="var(--part-dark)" strokeWidth="4" />
        </g>
      ))}
      <path d="M7 16L16 7V16Z" fill="var(--part-gold)" />
      <path
        d="M16 28L27 17H52L57 21H71L76 17H100L111 28V46H106V82H111V100L100 111H76L71 107H57L52 111H27L16 100V82H21V46H16Z"
        fill={face}
        stroke="var(--part-edge)"
      />
      <path d="M23 32L33 22H95L104 31V96L94 105H32L23 96Z" fill={rim} stroke="var(--part-line)" />
      <rect x="28" y="27" width="71" height="73" rx="8" stroke="var(--part-fins)" />
      <path
        d="M46 45V40L41 35M51 45V36M56 45V36M68 45V35M74 45V35M80 45V40L85 35M46 82V87L41 92M51 82V91M56 82V91M68 82V91M74 82V91M80 82V87L85 92"
        stroke="var(--part-fins)"
      />
      <g stroke="var(--part-line)" fill="var(--part-die)">
        <rect x="41" y="44" width="18" height="19" rx="2" />
        <rect x="41" y="66" width="18" height="16" rx="2" />
        <rect x="62" y="44" width="24" height="38" rx="2" />
      </g>
      <path
        d={pins(68, 49, 3, 6, 13) + pins(68, 65, 3, 6, 13)}
        stroke="var(--part-facet)"
        strokeWidth="4"
      />
      <path d="M45 49H55M45 54H55M45 72H55M45 76H55" stroke="var(--part-glint)" strokeWidth="2" />
      <circle cx="35" cy="34" r="1.7" fill="var(--part-line)" />
    </>
  );
}

function Memory({ face, rim }: Metals) {
  return (
    <>
      <path
        className="part-contour"
        d="M3 13L14 3H176L187 13V40H183V46H187V58H182V66H86V61H82V66H8V58H3V46H7V40H3Z"
        fill="var(--part-substrate)"
      />
      <path
        d={pins(11, 59, 24, 3, 7) + pins(89, 59, 31, 3, 7)}
        stroke="var(--part-gold)"
        strokeWidth="1.8"
      />
      <path d="M5 16L16 6H174L185 16V39H181V53H10V39H5Z" fill={face} stroke="var(--part-line)" />
      <path
        d="M10 21L21 10H169L180 21H131L125 27H65L59 21Z"
        fill="var(--part-hub)"
        stroke="var(--part-line)"
      />
      <path d="M14 19L21 12H169L176 19" stroke="var(--part-light)" strokeWidth="2.6" />
      {[14, 35, 56, 77, 96, 117, 138, 159].map((x) => (
        <g key={x} transform={`translate(${x} 31)`}>
          <path d="M0 0H17V18H0Z" fill="var(--part-dark)" stroke="var(--part-line)" />
          <path d="M3 3H14M3 14H10" stroke="var(--part-fins)" />
        </g>
      ))}
      <path d="M10 27H49L56 34M180 27H141L134 34M67 18H123" stroke={rim} strokeWidth="1.8" />
      <path d="M87 22L91 18M93 22L97 18M99 22L103 18" stroke="var(--part-light)" strokeWidth="2" />
    </>
  );
}

function Drive({ face, rim }: Metals) {
  return (
    <>
      <path
        className="part-contour"
        d="M3 8H14V3H155Q159 3 159 7V23A7 7 0 0 0 159 37V53Q159 57 155 57H14V52H3V43H9V39H3Z"
        fill="var(--part-substrate)"
      />
      <path
        d="M4 11H12M4 15H12M4 19H12M4 23H12M4 27H12M4 31H12M4 35H12M4 46H12M4 50H12M158 20A10 10 0 0 0 158 40"
        stroke="var(--part-gold)"
        strokeWidth="2.4"
      />
      <path
        d="M15 12L26 23M15 19L26 30M15 26L26 37M15 43H22L31 52H86L91 47M15 47H19L27 55H89L96 48M51 24L65 10H126L130 14"
        stroke="var(--part-fins)"
      />
      <path
        d={pins(28, 8, 5, 5, 6) + pins(133, 8, 4, 5, 5) + pins(130, 46, 4, 5, 5)}
        stroke={rim}
        strokeWidth="3"
      />
      <rect x="26" y="18" width="25" height="25" rx="2" fill={face} stroke="var(--part-edge)" />
      <path d="M32 36L37 24M38 36L43 24" stroke="var(--part-light)" strokeWidth="2.5" />
      {[61, 101].map((x) => (
        <g key={x} transform={`translate(${x} 13)`}>
          <rect width="35" height="33" rx="2" fill="var(--part-dark)" stroke="var(--part-line)" />
          <path d="M4 5H30M5 27H16M5 24H22" stroke="var(--part-fins)" strokeWidth="1.5" />
          <circle cx="29" cy="27" r="1.5" fill="var(--part-light)" />
        </g>
      ))}
    </>
  );
}

function Unified({ face, rim }: Metals) {
  return (
    <>
      <rect x="3" y="3" width="166" height="120" rx="12" className="part-contour" fill={face} />
      <rect
        x="10"
        y="10"
        width="152"
        height="106"
        rx="6"
        fill="var(--part-substrate)"
        stroke={rim}
        strokeWidth="2"
      />
      <path
        d={pins(21, 12, 32, 4, 4) + pins(21, 110, 32, 4, 4)}
        stroke="var(--part-gold)"
        strokeWidth="2"
      />
      <rect
        x="19"
        y="18"
        width="90"
        height="90"
        rx="4"
        fill="var(--part-dark)"
        stroke="var(--part-edge)"
      />
      <rect x="24" y="23" width="80" height="80" rx="2" fill="var(--part-die)" />
      {[0, 1, 2, 3].map((row) => (
        <g key={row} transform={`translate(27 ${26 + row * 19})`}>
          <path
            d={pins(0, 0, 5, 10, 16)}
            stroke="var(--part-facet)"
            strokeWidth="7"
            transform="translate(4 0)"
          />
          <rect x="52" width="22" height="16" fill="var(--part-dark)" stroke="var(--part-line)" />
          <path d="M56 5H70M56 10H66" stroke="var(--part-light)" />
        </g>
      ))}
      {[18, 66].map((y) => (
        <g key={y} transform={`translate(117 ${y})`}>
          <rect width="36" height="42" rx="3" fill="var(--part-dark)" stroke={rim} />
          <path d="M6 6H30M6 29H21M6 33H13" stroke="var(--part-fins)" strokeWidth="2" />
        </g>
      ))}
    </>
  );
}

const parts = { gpu: GraphicsCard, cpu: Processor, ram: Memory, storage: Drive, unified: Unified };

export const PartArt = memo(function PartArt({ kind, installed, className = '' }: PartArtProps) {
  const id = useId();
  const Part = parts[kind];
  return (
    <svg
      className={`part-art ${className}`}
      viewBox={bounds[kind]}
      data-installed={installed}
      fill="none"
      aria-hidden="true"
      focusable="false"
      strokeLinejoin="round"
    >
      {installed && (
        <defs>
          <linearGradient id={id + '-face'} x2=".16" y2="1">
            <stop stopColor="#77788a" />
            <stop offset=".33" stopColor="#484858" />
            <stop offset=".68" stopColor="#363641" />
            <stop offset="1" stopColor="#555567" />
          </linearGradient>
          <linearGradient id={id + '-rim'} x2="1" y2=".58">
            <stop stopColor="#8e8d9e" />
            <stop offset=".34" stopColor="#e3e3ec" />
            <stop offset=".43" stopColor="#cccbd7" />
            <stop offset=".77" stopColor="#7a7a8d" />
            <stop offset="1" stopColor="#b4b3c6" />
          </linearGradient>
        </defs>
      )}
      <Part
        face={installed ? `url(#${id}-face)` : 'var(--part-face)'}
        rim={installed ? `url(#${id}-rim)` : 'var(--part-rim)'}
      />
    </svg>
  );
});
