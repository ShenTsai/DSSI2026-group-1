<div align="center">

# Econ 5166 Project Proposal

### 第 1 組

**成員**：<br>
B13303082 柯典辰<br>
B13303057 蔡睿燊<br>
B13703038 李芸榛<br>
B13303096 馮芳英

</div>

---

## 1. 專案敘述：研究問題、動機與研究方法

### 1.1. 研究問題
臺大周遭 YouBike 2.0 站點的車輛數最適化調度問題

### 1.2. 研究動機
臺大校總區及其周遭捷運站點之公共自行車借還需求，高度受上下課鐘響時段、學期週期及校園活動影響，呈現出顯著的潮汐式時空流動特性。在早晨通勤尖峰，大量學生自公館站轉乘借車湧入校內，造成捷運站空站無車可借、校內教學館滿站無位可還；傍晚離校時則反之。我們的研究以臺大校總區周遭 YouBike 2.0 站點為對象，在全區總車輛數與各站停車柱容量限制下，結合歷史庫存快照與轉乘旅次紀錄，分析不同時段的借還需求分布，並建立車輛配置最佳化模型，以系統性降低站點缺與無位可還的失衡程度。

### 1.3. 資料來源
1. **[臺北市轉乘YouBike租借資料](https://data.taipei/dataset/detail?id=d51e8336-fceb-4275-a81a-2a246f4fca1b)**（臺北市資料大平臺）：
   * **資料集代碼**：`d51e8336-fceb-4275-a81a-2a246f4fca1b`（提供單位：臺北市政府交通局）。
   * **資料內容與欄位**：提供 2023 年臺北市各月份大眾運輸（公車/捷運）轉乘 YouBike 之完整租借交易資料，官方欄位包含：`借車時間`、`借車站`、`還車時間`、`還車站`、`租借時數`、`借車日期`。該資料集已封存完整 2023 年度歷史紀錄。
2. **歷史 YouBike 站點剩餘數量資料**（交通部 TDX 運輸資料流通服務平臺，歷史服務）：
   * **API**：`/v2/Historical/Bike/Availability/{City}`（[OpenAPI 規格](https://tdx.transportdata.tw/webapi/File/Swagger/V3/32ed55ef-5e29-4cb2-9513-092906a95ef4)），資料自 2021 年 6 月起提供，可下載 CSV 或 JSONL，單次查詢最多 7 日。
   * **欄位（CSV）**：`StationUID`、`StationID`、`ServiceStatus`（營運狀態）、`ServiceType`、`AvailableRentBikes`（可借車數）、`AvailableReturnBikes`（可還空位數）、`SrcUpdateTime`、`UpdateTime`、`GeneralBikes`（一般車）、`ElectricBikes`（電輔車）。
   * **站點容量與座標**：另由站點基本資料 API（`/v2/Historical/Bike/Station`）取得。
3. **中央氣象署逐時氣象觀測資料**（CODiS 氣候觀測資料查詢服務）：
   * 臺大周邊測站之逐時氣溫、降水量、相對溼度（`O-A0001-001` 僅提供即時觀測，歷史資料需由 CODiS 下載）。
4. **臺大行事曆與國定假日**：
   * 臺大教務處行事曆（開學、期中／期末考、寒暑假）、校園活動（社團博覽會、杜鵑花節、校慶等）、行政院人事行政總處辦公日曆表。

### 1.4. 研究方法

整體流程：**前置情境變數 → 資料前處理與真實需求還原 → 短期預測 → 單站最適車輛區間 → 全區馬可夫鏈 → 評分函數 → 配置模型比較 → 跨年度驗證**

#### 1.4.1. 前置情境變數
* 天氣：是否下雨、時雨量、氣溫、是否寒冷。
* 特殊日期：國定假日、連假、校園活動日（依臺大行事曆）。
* 日內時段：上學尖峰、午餐、放學尖峰、夜間（依臺大課程節次切分）。
* 週內：週一返校、週五離校、週末。
* 學期內：開學週、期中考週、期末考週、寒暑假。

#### 1.4.2. 資料前處理與真實需求還原
1. **站點篩選**：以座標篩選臺大周邊站點，排除非「正常營運」狀態的時段。
2. **站點容量**：記錄各站車柱數，容量越大代表可吸收的波動越大；追蹤期間內容量變動。
3. **真實可用車數**：
   * 電輔車需求較低，與一般車分開計算，不直接視為一般需求的可用供給。
   * **無效庫存**（故障、坐墊轉向、暫停服務）：若某站在有需求的時段（例如鄰站已空站、本站持續有人借車）仍長時間維持一定車數不再下降，將該下限視為無效庫存，從可用車數中扣除。
4. **調度事件排除**：短時間內車數大幅跳升或驟降（如一次 +10 輛）視為工人補車或移車，並以 OD 旅次對帳（庫存變化 − 旅次淨流入 = 未解釋變動），將其從借還需求中剔除。
5. **截斷需求還原**：空站時無法觀測借車需求、滿站時無法觀測還車需求。以「有車可借／有位可還的時間」作為暴露量估計需求率，例如 $\hat\lambda = \dfrac{\text{觀測借車數}}{\text{有車可借的分鐘數}}$，不以空站時段的零借車數低估需求。
6. **溢出需求**：比較某站滿站與未滿站時，鄰近站點的還車量差異，估計因滿站而轉往鄰站的需求並回補。

#### 1.4.3. 短期預測與「距離極值還有多久」
* 在時刻 $A$ 預測各站 $A+k$（$k$ = 10、30、60 分鐘）的車數與借還率，模型依序比較：歷史同時段平均（基準）、計數迴歸（Poisson／負二項）、LightGBM。
* 以時變生滅過程計算「首次達到空站／滿站的時間分配」，得到每站距離極值的預期時間，作為調度優先順序依據。
* 以時間序列切分（不打亂日期）評估預測誤差（RMSE、MAE）。

#### 1.4.4. 單站最適車輛區間（真實最適車輛曲線）
* 例：站點 S 有 20 個車位。因需求具隨機性，無法保證「永不」空站或滿站，因此改以機率目標設計：找出時段開始時的車數範圍，使未來 $H$ 小時內空站機率與滿站機率皆不超過 $\alpha$（如 5%），並在範圍內取預期未滿足需求最小的車數作為最適值。
* 對每站每時段計算，即得 24 小時最適車輛曲線與安全區間。
* 若安全區間不存在（容量不足以同時應付借與還），標記為「需時段中調度或擴充車柱」之站點。

#### 1.4.5. 全區時變馬可夫鏈
* 節點為臺大周邊各站，外加一個「區域外」節點，涵蓋騎出／騎入研究範圍的旅次。
* 由 OD 旅次估計各時段、各日型的轉移矩陣 $P_t(i,j)$（從 $i$ 借出的車還到 $j$ 的機率）與騎乘時間分配。
* 遞迴計算各站預期車數：下一時段車數 = 目前車數 − 借出 + 各站借出車輛依 $P_t$ 抵達本站的數量（受容量限制）。
* 用途：(a) 不調度時車輛自然往哪裡堆積；(b) 在全區總車數 $N$ 固定下，各站各時段的最適車數期望值；(c) 搭配臺大周邊實際道路距離矩陣，計算達成目標配置所需的調度量與成本。

#### 1.4.6. 評分函數
$$\text{Score} = w_R \cdot \text{借不到車次數} + w_D \cdot \text{還不了車次數} + w_M \cdot \text{調度搬運車數} + w_K \cdot \text{卡車行駛距離}$$
* **使用者觀點**：只計借不到與還不了的次數。
* **公司觀點**：調度成本加上服務不足的罰則。
* **綜合觀點**：兩者加權，並呈現不同權重下的取捨。
* MSE／RMSE 用於評估第 2 步的預測準確度；配置方案則以模擬後的 Score 比較，並計算與「事後最佳配置」（假設完全知道未來需求）之間的差距。

#### 1.4.7. 配置模型比較
彙整文獻常見方法，於驗證期以模擬計算 Score，選出最佳者：
1. 現況（不調整）
2. 容量一半／平均分配
3. 歷史同時段平均車數
4. 報童模型（臨界分位）
5. 生滅過程服務水準區間（第 3 步）
6. 全區整數規劃：總車數固定下最小化預期未滿足需求
7. 門檻調度策略（車數低於下限補車、高於上限移車）
8. （延伸）馬可夫決策過程／強化學習

#### 1.4.8. 跨年度驗證
以 2023 年資料建模，套用至 2024 年資料，比較模型與現況在借不到車、還不了車次數與調度成本上的差異，呈現對使用者與公司的改善幅度。

#### 1.4.9. 廠商訪談
訪談 YouBike 營運團隊，確認卡車載量、調度班表、成本結構與市府服務水準罰則，用以設定評分權重與成本參數。

---

## 2. 已有之 raw data

> 以下範本依各平臺官方欄位格式製作，站名與數值為示意，需由 DE 以實際下載之資料替換。

### 2.1. 臺北市轉乘 YouBike 租借資料（Raw Data 範本）
檔案格式：CSV（資料集代碼：`d51e8336-fceb-4275-a81a-2a246f4fca1b`）
```csv
借車時間,借車站,還車時間,還車站,租借時數,借車日期
2023-05-15 08:12:34,捷運公館站(2號出口),2023-05-15 08:21:10,臺大博雅館西側,516,2023-05-15
2023-05-15 08:14:02,捷運公館站(2號出口),2023-05-15 08:24:45,臺大普通教學館南側,643,2023-05-15
2023-05-15 17:35:18,臺大綜合體育館停車場前,2023-05-15 17:48:02,捷運公館站(3號出口),764,2023-05-15
2023-05-15 17:40:55,臺大女九舍西南側,2023-05-15 17:51:20,捷運公館站(1號出口),625,2023-05-15
```

### 2.2. 歷史 YouBike 站點剩餘數量資料（TDX Raw Data 範本）
檔案格式：CSV（API：`/v2/Historical/Bike/Availability/Taipei?Dates=2023-05-15&$format=CSV`）。選用 CSV 是因為只有 CSV 格式含 `GeneralBikes`／`ElectricBikes` 拆分欄位，可用於區分一般車與電輔車。
```csv
StationUID,StationID,ServiceStatus,ServiceType,AvailableRentBikes,AvailableReturnBikes,SrcUpdateTime,UpdateTime,GeneralBikes,ElectricBikes
TPE500101001,500101001,正常營運,2,42,40,2023-05-15T08:14:30+08:00,2023-05-15T08:15:05+08:00,40,2
TPE500101001,500101001,正常營運,2,38,44,2023-05-15T08:15:30+08:00,2023-05-15T08:16:05+08:00,36,2
TPE500101042,500101042,正常營運,2,52,4,2023-05-15T08:14:30+08:00,2023-05-15T08:15:05+08:00,51,1
```

### 2.3. 中央氣象署逐時觀測資料（CWA Raw Data 範本）
檔案格式：CODiS 下載之逐時觀測資料（測站：臺大周邊測站，站號與欄位名稱以 DE 實際下載檔案為準）
```csv
觀測時間,氣溫(℃),相對溼度(%),風速(m/s),降水量(mm)
2023-05-15 08:00,26.4,78,1.8,0.0
2023-05-15 17:00,28.1,82,2.1,0.5
```

---

## 3. 主要分析用資料需求

* **樣本時間**：
  * **建模期（訓練）**：2023-01-01 至 2023-12-31（轉乘租借資料涵蓋期間，可同時取得「庫存」與「旅次」）。
  * **驗證期（跨年度測試）**：2024 年全年（TDX 歷史庫存資料）。
* **樣本範圍**：臺大校總區及周邊（公館、科技大樓、溫州街、水源校區）YouBike 2.0 站點，初步以校總區邊界外擴約 100 公尺為篩選範圍。
* **時間粒度**：1 分鐘一格（TDX 原始快照依實際更新頻率聚合）。
* **分析單位**：站點 × 1 分鐘時段（Station–Slot Panel），另搭配四張輔助表。

### 3.1. 表 A：主分析面板（站點 × 1 分鐘）

| 欄位名稱 | 型態 | 定義與計算方式 | 來源 |
| :--- | :--- | :--- | :--- |
| `station_id` | String | 站點代號 | TDX |
| `slot_start` | Datetime | 時段起始時間（每 1 分鐘） | 衍生 |
| `capacity` | Int | 站點總車柱數 $C_i$ | TDX Station |
| `general_bikes` | Float | 時段內一般車平均在站數 | TDX `GeneralBikes` |
| `e_bikes` | Float | 時段內電輔車平均在站數（另行分析，不直接計入一般需求之有效供給） | TDX `ElectricBikes` |
| `open_docks` | Float | 時段內平均空位數 | TDX `AvailableReturnBikes` |
| `dead_stock` | Int | **無效庫存估計**：當日長時間未被借出之車輛數（故障、轉向坐墊、暫停服務） | 衍生（見 1.4.2 節） |
| `effective_bikes` | Float | **真實可用車數** = `general_bikes` − `dead_stock` | 衍生 |
| `empty_min` | Int | 時段內「真實可用車數 = 0」之分鐘數 | 衍生 |
| `full_min` | Int | 時段內「空位 = 0」之分鐘數 | 衍生 |
| `obs_rent` / `obs_return` | Int | 觀測借車／還車數（已扣除調度事件） | TDX 差分 + OD |
| `rebal_in` / `rebal_out` | Int | 辨識出之工人補車／移車數量 | 衍生（見 1.4.2 節） |
| `spillover_in` | Float | 估計因鄰站滿站而轉來本站還車之數量 | 衍生 |
| `lambda_hat` / `mu_hat` | Float | **還原後真實借車率／還車率**（次/分鐘，已校正截斷） | 衍生 |
| `rain_mm` / `is_rain` | Float / 0-1 | 時雨量、是否降雨 | CWA |
| `temp_c` / `is_cold` | Float / 0-1 | 氣溫、是否寒冷（門檻以敏感度分析決定，如 < 15°C） | CWA |
| `slot_type` | Cat | 日內時段：上學尖峰／午餐／放學尖峰／夜間／其他 | 依臺大節次 |
| `weekday` | Cat | 星期（用以捕捉週一返校、週五離校） | 衍生 |
| `is_holiday` | 0-1 | 國定假日、連假 | 人事行政總處 |
| `campus_event` | Cat | 校園活動日（社團博覽會、杜鵑花節、校慶等） | 臺大行事曆 |
| `academic_period` | Cat | 學期週別：開學週／一般週／期中考週／期末考週／寒暑假 | 臺大行事曆 |

### 3.2. 表 B–E：輔助資料表

| 表 | 主要欄位 | 用途 |
| :--- | :--- | :--- |
| **B. 站點屬性表** | `station_id`、站名、經緯度、`capacity`、`station_type`（捷運出口／教學區／宿舍餐飲／其他）、是否位於校內 | 站點篩選、分群 |
| **C. OD 轉移表** | 借車站、還車站、借車時段、日型（平日／假日／考試週）、旅次數、平均騎乘時間 | 估計馬可夫轉移矩陣 $P_t(i,j)$ 與騎乘延遲 |
| **D. 日曆情境表** | 日期、`is_holiday`、`campus_event`、`academic_period`、`weekday` | 前置情境變數 |
| **E. 站間距離矩陣** | 起站、迄站、實際道路行車距離（公尺）、行車時間 | 計算調度成本 |

### 3.3. 主分析面板預覽（數值為示意）

| station_id | slot_start | capacity | general_bikes | dead_stock | effective_bikes | empty_min | obs_rent | rebal_in | lambda_hat | is_rain | slot_type | academic_period |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 500101001 | 2023-05-15 08:00 | 82 | 6.2 | 3 | 3.2 | 4 | 18 | 0 | 2.10 | 0 | 上學尖峰 | 一般週 |
| 500101001 | 2023-05-15 08:10 | 82 | 3.0 | 3 | 0.0 | 10 | 0 | 0 | 2.10* | 0 | 上學尖峰 | 一般週 |
| 500101001 | 2023-05-15 08:20 | 82 | 19.5 | 3 | 16.5 | 0 | 5 | 16 | 1.80 | 0 | 上學尖峰 | 一般週 |
| … | … | … | … | … | … | … | … | … | … | … | … | … |

\* 該時段全程空站（截斷），`lambda_hat` 不以觀測借車數計算，而以相鄰未截斷時段與同情境歷史資料估計；第三列的 `rebal_in = 16` 為工人補車，不計入還車需求。

---

## 4. 假說與預期主要結果

### 4.1. 研究假說

* **H1：借還需求具明確的時空結構。** 上學尖峰時捷運出口站借車率高、教學區站還車率高；放學尖峰方向相反；午餐時段以宿舍、餐廳周邊短程往返為主。
* **H2：外生情境會系統性改變需求。** 降雨與寒冷降低整體借還率；週一早上捷運站借車增加、週五傍晚捷運站還車增加；考試週與活動日改變特定站點（如圖書館、活動場地周邊）的需求；國定假日與寒暑假大幅降低通勤需求。
* **H3：未經修正的資料會低估真實需求。** 若不處理截斷需求、無效庫存與調度事件，常空站站點的借車需求會被系統性低估，進而低估該站所需車輛數。
* **H4：時變最適配置優於靜態配置。** 在全區總車數不變下，依時段調整的最適車輛曲線，其評分（未滿足借還需求與調度成本）優於現況、容量一半、歷史平均等基準方案。
* **H5：模型具跨年度穩定性。** 以 2023 年建模之配置策略，套用於 2024 年資料時仍能維持改善效果。

### 4.2. 需求估計模型

以「未截斷時間」為暴露量（exposure）的計數迴歸（Poisson／負二項），估計真實借車率：

$$\log E[\text{Rent}_{i,s}] = \log(\text{Exposure}_{i,s}) + \alpha_i + \sum_k \gamma_k(\text{Slot}_k \times \text{Type}_i) + \beta_1\text{Rain}_s + \beta_2\text{Cold}_s + \beta_3\text{Exam}_s + \beta_4\text{MonAM}_s + \beta_5\text{FriPM}_s + \beta_6\text{Holiday}_s + \beta_7\text{Event}_s$$

* $\text{Exposure}_{i,s}$：時段 $s$ 內站點 $i$ 有車可借的分鐘數（空站期間不計入，藉此處理截斷）。
* $\alpha_i$：站點固定效應；$\text{Slot}_k \times \text{Type}_i$：日內時段與站點類型交互作用。
* 還車率以相同架構估計，暴露量改為「有空位可還」的分鐘數。

| 係數 | 預期符號 | 意義 |
| :--- | :---: | :--- |
| $\beta_1$（降雨）、$\beta_2$（寒冷） | − | 天候不佳減少騎乘 |
| $\gamma$（上學尖峰 × 捷運站）| + | 早上捷運站借車潮 |
| $\beta_4$（週一上午）| + | 返校人潮 |
| $\beta_6$（國定假日）| − | 通勤需求消失 |

### 4.3. 單站最適車輛區間

將站點視為時變生滅過程：還車使車數 +1（速率 $\mu_{i,t}$），借車使車數 −1（速率 $\lambda_{i,t}$），上限為容量 $C_i$。給定時段開始時的車數 $x$，可計算接下來 $H$ 小時內：

* 預期借不到車次數 $F_i(x)$、預期還不了車次數 $G_i(x)$；
* 空站機率 $P^{0}_i(x)$、滿站機率 $P^{C}_i(x)$。

由此得到兩項產出：

1. **安全區間** $[L_{i,t},\,U_{i,t}] = \{x : P^{0}_i(x) \le \alpha,\ P^{C}_i(x) \le \alpha\}$；
2. **最適車數** $x^*_{i,t} = \arg\min_x\ w_R F_i(x) + w_D G_i(x)$。

**全區配置**：

$$\min_{x}\ \sum_i \big[w_R F_i(x_i) + w_D G_i(x_i)\big] \quad \text{s.t.}\quad \sum_i x_i = N,\quad 0 \le x_i \le C_i$$

文獻指出單站的預期未滿足需求函數對初始車數具凸性，因此可用邊際貪婪法求解全區配置。

### 4.4. 預期主要圖表

1. **各站 24 小時最適車輛曲線**：$x^*_{i,t}$ 與安全區間帶狀圖，並疊上實際車數，直接呈現「何時偏離、偏離多少」。
2. **距離空站／滿站時間熱圖**：站點 × 時段，顏色表示預期多久後達到極值。
3. **配置方案評分比較圖**：各候選方案在使用者觀點、公司觀點與綜合評分下的表現。
4. **跨年度改善幅度圖**：2024 年套用模型前後，未滿足借還次數與調度成本的變化。

---

## 5. 預期限制

5.1. **真實需求無法直接觀測**：空站時無法得知有多少人想借、滿站時無法得知有多少人想還，也無法得知使用者原本想去哪一站。本研究以「未截斷暴露時間」與鄰站溢出估計還原需求，但這些估計仰賴假設（例如同情境下需求率相近），將以敏感度分析檢驗結果穩健性。

5.2. **轉乘資料只涵蓋部分旅次**：「臺北市轉乘 YouBike 租借資料」僅包含享有轉乘優惠的旅次，以此估計的轉移矩陣可能高估「捷運站 ↔ 校內」路線、低估校內短程移動。若能取得臺北市 YouBike 2.0 全量租借紀錄，將優先以全量資料估計轉移矩陣。

5.3. **無效庫存與調度事件為推估而非實際紀錄**：故障車、轉向坐墊與工人補車皆無官方標記，需以規則（如長時間未被借出、短時間大量跳動）判定，可能誤判，將比較不同門檻下的結果。

5.4. **「完全不空站、不滿站」無法保證**：需求具隨機性，無法保證任何時刻都不發生空站或滿站，因此本研究以「發生機率低於 $\alpha$」作為目標，而 $\alpha$ 與評分權重的設定帶有主觀性。

5.5. **模型假設與行為回饋**：馬可夫鏈假設下一站只取決於目前站點與時段；且配置改變後，使用者行為可能隨之改變（有車才有人借），以歷史資料模擬新配置的效果可能有偏差。

5.6. **TDX 資料取得成本**：TDX 歷史服務須註冊會員並以點數計費（計次 10 次／1 點、計量 20MB／1 點），單次查詢最多 7 日，需批次下載並事先估算所需點數。

5.7. **跨年度驗證受限**：轉乘旅次資料僅有 2023 年，2024 年驗證只能以庫存資料還原需求；且期間可能有站點增設、撤站或容量調整。

5.8. **調度成本參數**：若廠商不願受訪，調度成本將以站間行車距離與搬運車數作為代理，可能與實際營運成本有落差。

---

## 6. 角色分工表
* **Project Manager (PM)**：柯典辰
* **Data Engineer (DE)**：蔡睿燊、李芸榛
* **Data Analyst (DA)**：馮芳英、柯典辰、蔡睿燊

### Team

| Name | Student ID | GitHub Account | Role |
| --- | --- | --- | --- |
| 柯典辰 | B13303082 | peterko2005 | PM, DA |
| 蔡睿燊 | B13303057 | ShenTsai | DE, DA |
| 李芸榛 | B13703038 | JenniferjjLee | DE |
| 馮芳英 | B13303096 | phuonganhphung3007 | DA |

---

# 附錄：專案紀錄（Project Context）

本附錄取代原 `PROJECT.md`，保存 repo 設定、學生偏好、AI 工具紀錄、資料索引與貢獻紀錄。研究問題見 1.1 節，組員與分工見第 6 節 `Team`。未填項目不代表已確認。

## Repository Context

| Field | Details |
| --- | --- |
| Remote repository | https://github.com/ShenTsai/DSSI2026-group-1 |
| Target branch | main |
| Setup status | 已設定並同步 |
| Last push verification | 待核對 |

## Student Preferences

- Tool / artifact format: R／R Markdown（學生於 2026-11-17 計算每小時庫存波谷時明確選定；既有部分處理檔為 Jupyter，沿用各檔原格式）
- Report language: 繁體中文（台灣用語，zh-TW；教師預設，學生明確指定其他語言時優先沿用）
- Other explicit preferences: 尚未提供

## AI Agent Context

每位已確認學生一列；`Model` 只記學生提供或執行環境可靠顯示的名稱，未知時註明「完整型號未確認」。

| Student | AI tool / client | Model | Agent entrypoint | Source |
| --- | --- | --- | --- | --- |

## Data and Current Focus

| Field | Details |
| --- | --- |
| Data sources / documentation | 待填 |
| Unit of observation | 待填 |
| Current task / target variables | 待填 |
| Assignment constraints | 待填 |

## Data Artifacts

一個實際資料檔一列，依 [資料銜接規則](FINDING-RULES.md#資料銜接與檔案驗證) 填寫。

| Dataset | Role | Data file | Documentation | Processing notebook | Verification | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| 局屬氣象站天氣觀測（TDX，2024-07-01） | raw | [data/raw/局屬氣象站-天氣觀測報告資料2024-07-01.CSV](data/raw/局屬氣象站-天氣觀測報告資料2024-07-01.CSV) | [data/raw/weather_codebook.md](data/raw/weather_codebook.md) | not applicable (source) | 2026-10-14 readr 讀取：22,368 列 × 35 欄、233 站，欄位與 OAS 一致；`-99` 缺值代碼未處理 | `2786693db94e07c59a1d7e3c76bd73d626b5364e7ee3e8cb56d1b3642e9de3b3` |
| 臺北市 YouBike 站點剩餘數量（TDX，2026-10-01） | raw | [data/raw/臺北市公共自行車站點剩餘數量歷史資料2026-10-01.xlsx](data/raw/臺北市公共自行車站點剩餘數量歷史資料2026-10-01.xlsx) | [data/raw/youbike_codebook.md](data/raw/youbike_codebook.md) | not applicable (source) | 2026-10-14 readxl 讀取：1,048,575 列 × 10 欄、768 站，欄位與 OAS 一致；疑似因 Excel 列數上限截斷，尚不可直接分析 | `4f5de9bb380d515a07abd702893bef5df447219e2a2cef4094c61e6d397374e2` |
| 研究範圍內 YouBike 站點清單（2024–2025） | 站點篩選清單（供處理使用） | [data/processed/stations_in_field.csv](data/processed/stations_in_field.csv) | pending（processed-data 文件待建立） | [data/code/filter_stations_in_field.R](data/code/filter_stations_in_field.R) | 2026-11-30 依組員指定，以 `StationUID` 再人工加入 3 個多邊形外站點：`和平東路二段18巷口`（`TPE500101216`）、`大安區健康服務中心`（`TPE500101093`）、`臺科大側門(基隆路四段73巷)`（`TPE500101266`，2025-09-26 起出現，與 `臺灣科技大學側門` `TPE500101025` 是不同站）。乾淨 R 程序（`Rscript --vanilla`）重跑腳本並讀回：128 列 × 9 欄、123 個 `StationUID`；與前版（125 列、120 站，SHA-256 `fbf0c179…`）相比只多這 3 列，前版 125 列全數原樣保留；3 站在快照中皆無移位、未改名；多邊形未改動。前一批（2026-11-15）人工加入 11 站：臺灣科技大學正門／側門／後門、捷運臺電大樓站 1／2／2_1／5 號出口、大安運動中心與其停車場、臺大永齡生醫工程館、和平臥龍街口。2026-11-30 已依本版重跑 2024、2025 站點剩餘數量 parquet 與其文件（見下兩列）。2026-11-30 也已依本版重跑 `youbike_flow_hourly` 與 `youbike_trough_hourly`（2024、2025）及其文件。**下游待更新**：交易資料 `data/code/youbike_traffic_station_id_v7.ipynb` 需要 24 個原始票證月檔（`data/raw/2024-25YouBike2.0票證刷卡資料/`，不在本機），尚未重跑；依賴它的 `data/code/youbike_station_hourly_flow.ipynb`、`data/code/youbike_transition_probs.ipynb` 及 `data/processed/youbike_traffic/YouBike_traffic_doc.ipynb` 仍為 120 站版本，3 站在交易資料中被記為範圍外（`-1`）。`data/code/youbike_weather_hourly.Rmd`／`youbike_weather_15min.Rmd` 仍是 107 站、2024 年、舊路徑的版本，輸入與輸出檔都已不在 `data/processed/`，未重跑 | `21a7681ae0e8876fbe2d7534c1264f884f1b3c9836a9febc7124813030de9037` |
| 研究範圍內 YouBike 站點剩餘數量（TDX，2024 全年） | analysis | [data/processed/youbike_rental/youbike_rental_in_field_2024.parquet](data/processed/youbike_rental/youbike_rental_in_field_2024.parquet) | [data/processed/youbike_rental/youbike_rental_in_field_2024_doc.Rmd](data/processed/youbike_rental/youbike_rental_in_field_2024_doc.Rmd) | [data/code/youbike_rental_in_field.Rmd](data/code/youbike_rental_in_field.Rmd) | 2026-11-30（站點清單 123 站，SHA-256 `21a7681a…`）乾淨 R 程序 knit 執行並讀回：11,195,715 列 × 11 欄、120 站（清單中 2025 年才出現的 `臺大人文館`、`羅斯福路三段283巷`、`臺科大側門(基隆路四段73巷)` 在 2024 年無資料，屬預期）、356 天（10 天原始檔為空）；366 個原始檔依 [manifest](data/code/youbike_rental_raw_manifest.csv) 核對 SHA-256；無缺值、站點 × 時間無重複；與 120 站前版（`5c91e9b4…`）相比，原 120 站的 11,035,990 列完全相同，新增 `和平東路二段18巷口`、`大安區健康服務中心` 共 159,725 列（各 355 天）；`ServiceStatus` 代碼 `2`（21,007 列）依組員確認改為「停止營運」；文件 notebook 以乾淨 R 程序 knit，`EXPECTED_ROWS` 與綁定雜湊已更新，型別、鍵值、允許值、站點涵蓋等 assertions 全部通過 | `f5ab473ef912926af2073da8e341839a92f243c65904c856776d0c124321d022` |
| 研究範圍內 YouBike 站點剩餘數量（TDX，2025 全年） | analysis | [data/processed/youbike_rental/youbike_rental_in_field_2025.parquet](data/processed/youbike_rental/youbike_rental_in_field_2025.parquet) | [data/processed/youbike_rental/youbike_rental_in_field_2025_doc.Rmd](data/processed/youbike_rental/youbike_rental_in_field_2025_doc.Rmd) | [data/code/youbike_rental_in_field_2025.Rmd](data/code/youbike_rental_in_field_2025.Rmd) | 2026-11-30（站點清單 123 站，SHA-256 `21a7681a…`）乾淨 R 程序 knit 執行並讀回：6,549,366 列 × 11 欄，欄位與型別同 2024 年版本；123 站全部有資料、362 天（2025-02-12、02-17、02-27 原始檔只有範圍外 1 列）；365 個原始檔依 [manifest](data/code/youbike_rental_raw_manifest_2025.csv) 核對 SHA-256；無缺值、站點 × 時間無重複；與 120 站前版（`d059c145…`）相比，原 120 站的 6,458,380 列完全相同，新增 3 站共 90,986 列（`和平東路二段18巷口`、`大安區健康服務中心` 各 362 天；`臺科大側門(基隆路四段73巷)` 2025-09-26 起 97 天）；`ServiceStatus` 代碼 `2`（54 列）同樣改為「停止營運」；同站更新間隔中位數由年初約 2 分鐘拉長到 12 月約 7 分鐘，每日列數約為 2024 年一半；文件 notebook 以乾淨 R 程序 knit，assertions 全部通過 | `317199e6aa1cb9dfa16eb888b3f47ac953f25ef513a0bc86f1264553606a0b10` |
| 臺北站（466920）逐時天氣（TDX 局屬氣象站，2024 全年） | analysis | [data/processed/weather_taipei_2024_hourly.csv](data/processed/weather_taipei_2024_hourly.csv) | pending（processed-data 文件待建立） | [data/code/weather_taipei_2024.Rmd](data/code/weather_taipei_2024.Rmd) | 2026-10-18 乾淨 R 程序 knit 執行並讀回：8,784 列 × 6 欄（`datetime`、`Temp`、`HUMD`、`D24R`、`D24R_trace`、`rain`），逐時連續不重複；366 個原始檔依 [manifest](data/code/weather_raw_manifest.csv) 核對 SHA-256；`-99` 轉 `NA`，`-990` 依資料型態視為雨跡（尚未經文件確認）；`rain` 1／0／NA = 853／7,840／91 小時 | `fe3af4b782fe20a91b602b218150bc33a7bf3436963dca4f8b217d2a7a659fa3` |
| 臺北站（466920）逐時天氣（TDX 局屬氣象站，2025 全年） | analysis | [data/processed/weather_taipei_2025_hourly.csv](data/processed/weather_taipei_2025_hourly.csv) | pending（processed-data 文件待建立） | [data/code/weather_taipei_2025.Rmd](data/code/weather_taipei_2025.Rmd) | 2026-11-08 比照 2024 年版本，乾淨 R 程序 knit 執行並讀回：8,760 列 × 6 欄，逐時連續不重複；365 個原始檔依 [manifest](data/code/weather_raw_manifest_2025.csv) 核對 SHA-256；`-99`／`-990` 規則同 2024；`Temp` 缺 155 小時（2024 年 46）；`rain` 1／0／NA = 910／7,621／229 小時 | `48775131d3b4d7af851a2a438327dd23bf0d8947b8ef7f514bd0ce9ad2116619` |
| YouBike 站點 × 整點狀態與臺北站天氣（2024 全年） | analysis | [data/processed/youbike_weather_hourly_2024.parquet](data/processed/youbike_weather_hourly_2024.parquet) | pending（processed-data 文件待建立） | [data/code/youbike_weather_hourly.Rmd](data/code/youbike_weather_hourly.Rmd) | 2026-11-07（107 站）乾淨 R 程序 knit 執行並讀回：939,888 列（107 站 × 8,784 小時）× 15 欄，站點 × 時間無重複；每小時取 t 之前最後一筆狀態，跨越無資料日或超過 24 小時者設為 `NA` 並記錄原因；可用狀態 854,311 站時（90.9%）；天氣以 `datetime` 多對一合併；原 86 站的列與舊版完全相同 | `2b35d579fabdbee26444b80a628383ab5fcbdc55c6c4e14f0cc13fab81242b51` |
| 臺北站（466920）每 15 分鐘天氣（TDX 局屬氣象站，2024 全年） | analysis | [data/processed/weather_taipei_2024_15min.csv](data/processed/weather_taipei_2024_15min.csv) | pending（processed-data 文件待建立） | [data/code/weather_taipei_2024_15min.Rmd](data/code/weather_taipei_2024_15min.Rmd) | 2026-10-19 乾淨 R 程序 knit 執行並讀回：35,136 列 × 7 欄，每 15 分鐘連續不重複；規則沿用逐時版，`D24R`／`rain` 只用區間 (t − 15, t] 內讀數，`Temp`／`HUMD` 可回看 30 分鐘（組員決定，`weather_age_min` 記錄讀數年齡）；`Temp` 缺 276 個時段；`rain` 1／0／NA = 1,527／31,967／1,642 | `6a12d0545fa5dba474ee085d08536b58d74ab012a5cf55347cabb7b48bf8d9d7` |
| 臺北站（466920）每 15 分鐘天氣（TDX 局屬氣象站，2025 全年） | analysis | [data/processed/weather_taipei_2025_15min.csv](data/processed/weather_taipei_2025_15min.csv) | pending（processed-data 文件待建立） | [data/code/weather_taipei_2025_15min.Rmd](data/code/weather_taipei_2025_15min.Rmd) | 2026-11-08 比照 2024 年版本，乾淨 R 程序 knit 執行並讀回：35,040 列 × 7 欄，每 15 分鐘連續不重複；規則同 2024 年 15 分鐘版（`Temp`／`HUMD` 可回看 30 分鐘）；365 個原始檔依 [manifest](data/code/weather_raw_manifest_2025.csv) 核對 SHA-256；`Temp` 缺 789 個時段（2.3%）；`rain` 1／0／NA = 1,685／31,253／2,102 | `76637e5ee8bbc22748afff69b967e5a4874b2a8701c002452b071c50945b3882` |
| 臺北站（466920）逐時天氣（2024–2025 合併） | analysis | [data/processed/weather/weather_taipei_hourly_2024_2025.parquet](data/processed/weather/weather_taipei_hourly_2024_2025.parquet) | [data/processed/weather/weather_taipei_hourly_2024_2025_doc.Rmd](data/processed/weather/weather_taipei_hourly_2024_2025_doc.Rmd) | [data/code/weather_taipei_combine_2024_2025.Rmd](data/code/weather_taipei_combine_2024_2025.Rmd) → [data/code/weather_taipei_hourly_rain_amount.Rmd](data/code/weather_taipei_hourly_rain_amount.Rmd) | 2026-11-08 乾淨 R 程序 knit 合併程式與文件：上方 2024、2025 逐時 CSV 依 SHA-256 綁定後直向合併，數值不變；17,544 列 × 6 欄，`datetime` 轉為 `timestamp[us, tz=Asia/Taipei]`，逐時連續不重複；跨年邊界 `D24R` 皆為 0、`rain` 無誤標；寫出後讀回一致、重跑 hash 相同；`Temp` 缺 201、`rain` 缺 320 小時。2026-11-20 新增 `rain_1h_mm`（該小時雨量 mm，同一累積日內 `D24R` 相鄰整點相減，01:00 為新累積日起點）並覆寫：乾淨 R 程序 knit，原 6 欄數值不變；17,544 列 × 7 欄；無負值，`rain` = 0 時皆為 0，634 個完整累積日逐時加總等於當日 `D24R`；`rain_1h_mm` 缺 327 小時；讀回一致、重跑 hash 相同；文件已重新 knit 通過 | `c8e7fe27119fc322aa134f6f58d7ece5db7597209dcc622531316c0d83362b2a` |
| YouBike 站點 × 15 分鐘狀態與臺北站天氣（2024 全年） | analysis | [data/processed/youbike_weather_15min_2024.parquet](data/processed/youbike_weather_15min_2024.parquet) | pending（processed-data 文件待建立） | [data/code/youbike_weather_15min.Rmd](data/code/youbike_weather_15min.Rmd) | 2026-11-07（107 站）乾淨 R 程序 knit 執行並讀回：3,759,552 列（107 站 × 35,136 時段）× 16 欄，站點 × 時間無重複；狀態取法與缺值規則同整點版；可用狀態 3,417,374（90.9%）；:00 時點與整點版 panel 完全一致；原 86 站的列與舊版完全相同 | `4a5dc43c597ff2f9aa72fb21bc5d751bf3183f4e7d5026ab130996b9a5885325` |
| 2024 日曆（上班日、上課學期） | analysis（日曆共變數） | [data/processed/calendar_2024.csv](data/processed/calendar_2024.csv) | pending（processed-data 文件待建立） | 原由 [data/code/youbike_flow_hourly.Rmd](data/code/youbike_flow_hourly.Rmd) 產生；2026-11-15 起該檔不再產生日曆，現由組員手動修正並以 [data/code/calendar_semester_buffer.R](data/code/calendar_semester_buffer.R) 維護 | **待重新核對**：目前檔案 SHA-256 為 `0625623f…`，與本列記錄不同（組員已修正勞動節與學期緩衝）。以下為 2026-10-18 原始版本紀錄：2026-10-18 乾淨 R 程序 knit 執行並讀回：366 列 × 5 欄，日期連續不重複；`weekday` = 上班日（排除國定假日與颱風假，2/17 補班為 1），`semester` = 112-2（2024-02-19–06-09）與 113-1（2024-09-02–12-20），日期由組員確認；上班日 244 天、學期內 222 天 | `f95e69ce018015334456d049a2cb9492ed2a7be6a689b1abb17d8adfcd20a115` |
| YouBike 站點 × 小時車數變化、騎乘淨流量與調度（2024 全年） | analysis | [data/processed/youbike_flow_hourly/youbike_flow_hourly_2024.parquet](data/processed/youbike_flow_hourly/youbike_flow_hourly_2024.parquet) | [data/code/youbike_flow_hourly.Rmd](data/code/youbike_flow_hourly.Rmd)（processed-data 文件待建立） | [data/code/youbike_flow_hourly.Rmd](data/code/youbike_flow_hourly.Rmd) | 2026-11-30 站點清單由 120 站改為 123 站（補入 `和平東路二段18巷口`、`大安區健康服務中心`、`臺科大側門(基隆路四段73巷)`）後以乾淨 R 程序 knit 重跑並讀回：1,080,432 列（123 站 × 8,784 小時）× 19 欄，(`station_id`, `datetime`) 不重複；輸入綁定 123 站清單（`21a7681a…`）與 2024 站點剩餘數量 parquet（`f5ab473e…`）；與 120 站前版（`8739d7f0…`）比對，原 120 站各列逐值相同，新增列只有這 3 站（`臺科大側門(基隆路四段73巷)` 2024 年全年 `in_service` = 0）；流量可用 964,051 站時，`in_service` = 0 的 76,848 站時（含 2025 年才出現的 3 站）無流量；assertion 確認步加總等於兩快照差；格式比照 `youbike_station_hourly_flow_2024_2025.parquet`（`datetime` = 小時開始，文字），不含天氣與日曆；單步 \|變化\| ≥ 10 視為調度，占 \|淨流量\| 3.4%；`rider_return`／`rider_rent` 不可當借還次數 | `5435f64b8a4bd55f5cb78bb63eef9c79bf111b73994e038c1d5ec4418f675be4` |
| YouBike 站點 × 小時車數變化、騎乘淨流量與調度（2025 全年） | analysis | [data/processed/youbike_flow_hourly/youbike_flow_hourly_2025.parquet](data/processed/youbike_flow_hourly/youbike_flow_hourly_2025.parquet) | [data/code/youbike_flow_hourly.Rmd](data/code/youbike_flow_hourly.Rmd)（processed-data 文件待建立） | [data/code/youbike_flow_hourly.Rmd](data/code/youbike_flow_hourly.Rmd) | 2026-11-30 與 2024 年同一程式、同一規則（123 站清單）knit 重跑並讀回：1,077,480 列（123 站 × 8,760 小時）× 19 欄，(`station_id`, `datetime`) 不重複；輸入綁定 2025 站點剩餘數量 parquet（`317199e6…`）；與 120 站前版（`05b0af60…`）比對，原 120 站各列逐值相同；`臺科大側門(基隆路四段73巷)` 自 2025-09-26 起啟用 2,328 小時；流量可用 1,051,506 站時；assertion 確認步加總等於兩快照差。**限制**：2025 年 4 月起每站每小時更新筆數降到 3–5 筆，單步涵蓋多筆騎乘，≥ 10 輛門檻把騎乘誤判為調度（調度占 \|淨流量\| 由 1–3 月 0.8%–2.8% 升到 4–12 月 17%–46%（各月比例取自 120 站版本），全年 25.1%），**4 月起的調度／騎乘拆分不可直接使用**，`net_flow` 不受影響；判定方式待組員決定 | `fb778396f8da87e38f28a9f25127e6ec5e634c3f1b02ee30eacdcaa8cdd27a9a` |
| YouBike 站點 × 小時局部庫存波谷、借車與還車有效暴露時間、實際運作車柱數（2024 全年） | analysis | [data/processed/youbike_trough_hourly/youbike_trough_hourly_2024.parquet](data/processed/youbike_trough_hourly/youbike_trough_hourly_2024.parquet) | [data/processed/youbike_trough_hourly/youbike_trough_hourly_2024_doc.Rmd](data/processed/youbike_trough_hourly/youbike_trough_hourly_2024_doc.Rmd) | [data/code/youbike_trough_hourly.Rmd](data/code/youbike_trough_hourly.Rmd) | 2026-11-30 站點清單由 120 站改為 123 站後重跑，乾淨 R 程序 knit 處理 notebook 與文件並讀回：1,080,432 列（123 站 × 8,784 小時）× 19 欄，(`station_id`, `datetime`) 不重複；與 120 站前版（`30e2e438…`）比對，原 120 站各列 19 欄逐值相同（更早的 11 欄版 `dfdf228c…`）。借車端依期中簡報第 6、8 頁：`trough_bikes` = 小時內最低可借車數 b，`exposure_rent_min` = 60 − 停在 b 的分鐘數。還車端：滿站 = 可借車數等於實際運作車柱數（可借 + 可還，即可還空位 = 0），`exposure_return_min` = 60 − `minutes_full`；另有 `docks_start/min/max` 與官方 `BikesCapacity`（每日站點檔，730 檔以 `data/code/youbike_station_raw_manifest.csv` 逐檔綁定 SHA-256）。整點快照與 `youbike_flow_hourly_2024`（`5435f64b…`）完全相同；人工核對公館站 2 號出口 08 時（借車端）與臺科大後門 01 時（還車端）一致；文件 notebook knit 通過。**限制**：整小時車數不變但有車的站時（13.8%）借車暴露為 0；整小時滿站（1.1%）還車暴露為 0；13.7% 站時實際運作車柱數少於官方；5 個大站有 99 上限（`capped_99`，新增 3 站沒有） | `cd1ee0c976da604e8dee2c785f92e80245d1b29c79838861e5bf4a91c705dcaa` |
| YouBike 站點 × 小時局部庫存波谷、借車與還車有效暴露時間、實際運作車柱數（2025 全年） | analysis | [data/processed/youbike_trough_hourly/youbike_trough_hourly_2025.parquet](data/processed/youbike_trough_hourly/youbike_trough_hourly_2025.parquet) | [data/processed/youbike_trough_hourly/youbike_trough_hourly_2025_doc.Rmd](data/processed/youbike_trough_hourly/youbike_trough_hourly_2025_doc.Rmd) | [data/code/youbike_trough_hourly.Rmd](data/code/youbike_trough_hourly.Rmd) | 2026-11-30 與 2024 年同一程式、同一規則（123 站清單）重跑並讀回：1,077,480 列（123 站 × 8,760 小時）× 19 欄，(`station_id`, `datetime`) 不重複；與 120 站前版（`1532b91f…`）比對，原 120 站各列逐值相同（更早的 11 欄版 `1985400e…`）；整點快照與 `youbike_flow_hourly_2025`（`fb778396…`）完全相同；文件 notebook knit 通過。**限制**：整小時車數不變但有車的站時占 20.8%（4 月起 19%–29%，更新稀疏），整小時滿站 0.5%；22.3% 站時實際運作車柱數少於官方；5 個大站有 99 上限（`capped_99`） | `b3e4f6f390d68a3dcb48ebdfc2cab37a18f784e610241a2025394b5a46cfe9d5` |
| 需求建模強化日曆（2024–2025，含外生事件與政策爬坡） | analysis（需求／OD／佇列共用衍生檔） | [data/processed/demand_modeling/calendar_enriched_2024_2025.csv](data/processed/demand_modeling/calendar_enriched_2024_2025.csv) | pending（processed-data 文件待建立） | [finding/demand_modeling/test/benchmark_engine.py](finding/demand_modeling/test/benchmark_engine.py) | 2026-12-05 自 `proposal/contents/code` 歸位至 `data/processed/demand_modeling/` 並核對 SHA-256（186,034 bytes） | `1ca1c1c97924ee09779d21107690500745393cf128e5ca750d989c558a417cf7` |
| 需求建模整數分鐘去秒主面板（2024–2025，123 站） | analysis（需求／OD／佇列／評估共用主面板） | [data/processed/demand_modeling/panel_minute_floored_2024_2025.parquet](data/processed/demand_modeling/panel_minute_floored_2024_2025.parquet) | pending（processed-data 文件待建立） | [finding/demand_modeling/test/benchmark_engine.py](finding/demand_modeling/test/benchmark_engine.py) | 2026-12-05 自 `proposal/contents/code` 歸位至 `data/processed/demand_modeling/` 並核對 SHA-256（30,022,098 bytes） | `d9bff0e360258e759b59c07503c6c6bfe639cab4b7a8c87d52c2eaee4ee35ce0` |
| 123 站連續功能特徵（SVD 波形軸、潮汐極性、地理核座標） | analysis（空間／功能特徵） | [data/processed/demand_modeling/station_continuous_features.csv](data/processed/demand_modeling/station_continuous_features.csv) | pending（processed-data 文件待建立） | [finding/demand_modeling/test/benchmark_engine.py](finding/demand_modeling/test/benchmark_engine.py) | 2026-12-05 自 `proposal/contents/code` 歸位至 `data/processed/demand_modeling/` 並核對 SHA-256（58,536 bytes） | `0bc9ad374ac687d4d500fe163b82dfe1e97bc5145e5d9fabf3ecac2b63368039` |
| 第一代 OSM 自行車路網 123×123 最短路徑距離矩陣 | analysis（路網距離矩陣） | [data/processed/demand_modeling/station_bike_network_distances.npz](data/processed/demand_modeling/station_bike_network_distances.npz) | pending（processed-data 文件待建立） | [finding/demand_modeling/test/bike_network_distance_benchmark.py](finding/demand_modeling/test/bike_network_distance_benchmark.py) | 2026-12-05 自 `proposal/contents/code` 歸位至 `data/processed/demand_modeling/` 並核對 SHA-256（201,329 bytes） | `6ef6cbb14fd243aea1da25510597a1729939e903168e59b7e2e37d977daf51b5` |
| 第二代人類騎乘 V2 路網 123×123 最短路徑距離矩陣 | analysis（路網距離矩陣） | [data/processed/demand_modeling/station_human_bike_network_v2.npz](data/processed/demand_modeling/station_human_bike_network_v2.npz) | pending（processed-data 文件待建立） | [finding/demand_modeling/test/bike_network_distance_benchmark.py](finding/demand_modeling/test/bike_network_distance_benchmark.py) | 2026-12-05 自 `proposal/contents/code` 歸位至 `data/processed/demand_modeling/` 並核對 SHA-256（201,362 bytes） | `f1b2b1d60aa6c9eb02a048bdbee7ce07a2aa462a9cbb6af09476551b7137a980` |
| 臺大校總區邊界多邊形（搭配 `data/processed/spatial/osm_pbf_cache/`） | analysis（空間路網邊界） | [data/processed/spatial/ntu_campus_boundary.geojson](data/processed/spatial/ntu_campus_boundary.geojson) | pending（processed-data 文件待建立） | not available（自空間地圖資源複製獨立化） | 2026-12-05 複製至 `data/processed/spatial/` 並核對 SHA-256（1,247 bytes），供路網程式自給自足使用 | `f019bc397a5f1fd34a5db3dd9e959e4986facefe2385bb64543efe694e877066` |

路徑與連結相對於本專案根目錄。Role 記錄 raw／analysis／train／test 或已確認用途；Verification 說明實際執行的檢查、日期與限制，未完成時明列 pending／failed。SHA-256 由實際檔案計算。外部整理檔沒有產生程式可記 not available；原始來源可記 not applicable (source)。

## Key Contributions

每項貢獻一列，須附實際包含該成果的 commit 連結或 SHA。未 commit 標「待提交」，未核對標「待核對」；已 commit 但未核對遠端標「推送待核對」。

| Name | Contribution | Commit reference |
| --- | --- | --- |
| 待填 | 待填 | 待填 |
