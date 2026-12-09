import "@ant-design/v5-patch-for-react-19";
import "antd/dist/reset.css";
import { App as AntApp, ConfigProvider, theme } from "antd";
import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ConfigProvider
      theme={{
        algorithm: theme.darkAlgorithm,
        token: {
          colorPrimary: "#2b9e91",
          colorSuccess: "#4a9e74",
          colorWarning: "#c79246",
          colorError: "#c85c6c",
          colorInfo: "#2b9e91",
          colorBgBase: "#0b0d11",
          colorBgContainer: "#161b23",
          colorBgElevated: "#161b23",
          colorBorder: "#232934",
          colorBorderSecondary: "#232934",
          colorText: "#f1f3f6",
          colorTextSecondary: "#949fad",
          colorTextTertiary: "#65707e",
          borderRadius: 10,
          fontFamily:
            "'Geist', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', system-ui, sans-serif",
          fontFamilyCode:
            "'Geist Mono', 'JetBrains Mono', 'SFMono-Regular', Consolas, monospace"
        },
        components: {
          Button: {
            controlHeightLG: 44,
            primaryShadow: "none",
            defaultShadow: "none",
            primaryColor: "#081211"
          },
          Input: {
            activeBorderColor: "#2b9e91",
            hoverBorderColor: "#363f4f",
            activeShadow: "none"
          },
          Popover: {
            colorBgElevated: "#161b23"
          },
          Tooltip: {
            colorBgSpotlight: "#1c212b",
            colorTextLightSolid: "#f1f3f6"
          }
        }
      }}
    >
      <AntApp>
        <App />
      </AntApp>
    </ConfigProvider>
  </React.StrictMode>
);
