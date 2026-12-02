import type { Config } from "tailwindcss";

// Kaikau brand: violet taken from the logo background (#A65DE5)
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        kaikau: {
          50: "#f7f1fd",
          100: "#efe3fb",
          200: "#dec6f7",
          300: "#c9a0f0",
          400: "#b67ce9",
          500: "#a65de5",
          600: "#8f43d1",
          700: "#7634ad",
          800: "#5d2b88",
          900: "#3f1d5c",
        },
        ink: { DEFAULT: "#23202a", soft: "#55505f", faint: "#8a8494" },
        paper: "#fcfbfe",
        line: "#ebe7f1",
      },
      fontFamily: {
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      keyframes: {
        pulseDot: { "0%,80%,100%": { opacity: "0.25" }, "40%": { opacity: "1" } },
        rise: { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "none" } },
      },
      animation: { pulseDot: "pulseDot 1.2s infinite ease-in-out", rise: "rise .35s ease-out both" },
    },
  },
  plugins: [],
};
export default config;
