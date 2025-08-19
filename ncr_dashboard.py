import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="NCR Ride-Sharing Analytics Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem;
    }
    .insight-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
    }
    .section-header {
        color: #2e86ab;
        font-size: 1.8rem;
        margin: 2rem 0 1rem 0;
        border-bottom: 2px solid #2e86ab;
        padding-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_and_clean_data():
    """Load and clean the NCR ride bookings data"""
    try:
        df = pd.read_csv('ncr_ride_bookings.csv')
        
        # Clean the data
        df['Booking ID'] = df['Booking ID'].str.replace('"', '')
        df['Customer ID'] = df['Customer ID'].str.replace('"', '')
        
        # Convert dates
        df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d-%m-%Y %H:%M:%S')
        df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
        df['Hour'] = df['DateTime'].dt.hour
        df['DayOfWeek'] = df['DateTime'].dt.day_name()
        df['Month'] = df['DateTime'].dt.month
        df['Year'] = df['DateTime'].dt.year
        
        # Convert numeric columns
        numeric_columns = ['Booking Value', 'Ride Distance', 'Driver Ratings', 'Customer Rating']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def create_kpi_metrics(df):
    """Create KPI metrics"""
    total_bookings = len(df)
    completed_bookings = len(df[df['Booking Status'] == 'Completed'])
    total_revenue = df[df['Booking Status'] == 'Completed']['Booking Value'].sum()
    avg_rating = df['Driver Ratings'].mean()
    unique_customers = df['Customer ID'].nunique()
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="🚗 Total Bookings",
            value=f"{total_bookings:,}",
            delta=f"{completed_bookings/total_bookings:.1%} completion rate"
        )
    
    with col2:
        st.metric(
            label="💰 Total Revenue",
            value=f"₹{total_revenue:,.0f}",
            delta=f"₹{total_revenue/completed_bookings:.0f} avg/ride"
        )
    
    with col3:
        st.metric(
            label="👥 Unique Customers",
            value=f"{unique_customers:,}",
            delta=f"{total_bookings/unique_customers:.1f} rides/customer"
        )
    
    with col4:
        st.metric(
            label="⭐ Average Rating",
            value=f"{avg_rating:.2f}/5.0",
            delta="Driver Rating"
        )
    
    with col5:
        completion_rate = completed_bookings/total_bookings * 100
        st.metric(
            label="✅ Success Rate",
            value=f"{completion_rate:.1f}%",
            delta="Completion Rate"
        )

def vehicle_type_analysis(df):
    """Analyze vehicle type performance"""
    st.markdown('<div class="section-header">🚗 Vehicle Type Analysis</div>', unsafe_allow_html=True)
    
    # Vehicle type summary
    vehicle_summary = df.groupby('Vehicle Type').agg({
        'Booking ID': 'count',
        'Booking Value': ['sum', 'mean'],
        'Ride Distance': ['sum', 'mean'],
        'Customer ID': 'nunique',
        'Booking Status': lambda x: (x == 'Completed').sum()
    }).round(2)
    
    vehicle_summary.columns = [
        'Total_Bookings', 'Total_Revenue', 'Avg_Booking_Value',
        'Total_Distance', 'Avg_Distance', 'Unique_Customers', 'Completed_Rides'
    ]
    
    vehicle_summary['Completion_Rate'] = (vehicle_summary['Completed_Rides'] / vehicle_summary['Total_Bookings'] * 100).round(2)
    vehicle_summary['Market_Share'] = (vehicle_summary['Total_Bookings'] / vehicle_summary['Total_Bookings'].sum() * 100).round(2)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Market share pie chart
        fig_pie = px.pie(
            values=vehicle_summary['Total_Bookings'],
            names=vehicle_summary.index,
            title="Market Share by Vehicle Type",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        # Revenue by vehicle type
        fig_bar = px.bar(
            x=vehicle_summary.index,
            y=vehicle_summary['Total_Revenue'],
            title="Total Revenue by Vehicle Type",
            color=vehicle_summary['Total_Revenue'],
            color_continuous_scale='viridis'
        )
        fig_bar.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Detailed table
    st.subheader("📊 Detailed Vehicle Type Performance")
    st.dataframe(vehicle_summary.sort_values('Total_Bookings', ascending=False), use_container_width=True)
    
    # Top performer insights
    top_vehicle = vehicle_summary.loc[vehicle_summary['Total_Bookings'].idxmax()]
    st.markdown(f"""
    <div class="insight-box">
    <h4>🏆 Top Performing Vehicle Type: {top_vehicle.name}</h4>
    <ul>
    <li>Total Bookings: {top_vehicle['Total_Bookings']:,} ({top_vehicle['Market_Share']:.1f}% market share)</li>
    <li>Total Revenue: ₹{top_vehicle['Total_Revenue']:,.0f}</li>
    <li>Completion Rate: {top_vehicle['Completion_Rate']:.1f}%</li>
    <li>Average Revenue: ₹{top_vehicle['Avg_Booking_Value']:,.0f} per ride</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def booking_status_analysis(df):
    """Analyze booking status patterns"""
    st.markdown('<div class="section-header">📊 Booking Status Analysis</div>', unsafe_allow_html=True)
    
    status_counts = df['Booking Status'].value_counts()
    status_percent = (status_counts / len(df) * 100).round(2)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Status distribution
        fig_status = px.pie(
            values=status_counts.values,
            names=status_counts.index,
            title="Overall Booking Status Distribution",
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig_status, use_container_width=True)
    
    with col2:
        # Status by vehicle type heatmap
        status_vehicle = pd.crosstab(df['Vehicle Type'], df['Booking Status'], normalize='index') * 100
        
        fig_heatmap = px.imshow(
            status_vehicle.values,
            x=status_vehicle.columns,
            y=status_vehicle.index,
            title="Booking Status by Vehicle Type (%)",
            color_continuous_scale='RdYlBu_r',
            text_auto=True
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # Status breakdown
    st.subheader("📋 Status Breakdown")
    for status, count in status_counts.items():
        percentage = status_percent[status]
        st.write(f"**{status}**: {count:,} bookings ({percentage:.1f}%)")

def temporal_analysis(df):
    """Analyze temporal patterns"""
    st.markdown('<div class="section-header">⏰ Temporal Patterns</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Hourly pattern
        hourly_bookings = df['Hour'].value_counts().sort_index()
        fig_hourly = px.line(
            x=hourly_bookings.index,
            y=hourly_bookings.values,
            title="Hourly Booking Pattern",
            markers=True
        )
        fig_hourly.update_layout(xaxis_title="Hour of Day", yaxis_title="Number of Bookings")
        st.plotly_chart(fig_hourly, use_container_width=True)
    
    with col2:
        # Day of week pattern
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = df['DayOfWeek'].value_counts().reindex(day_order)
        
        fig_daily = px.bar(
            x=day_counts.index,
            y=day_counts.values,
            title="Daily Booking Pattern",
            color=day_counts.values,
            color_continuous_scale='blues'
        )
        st.plotly_chart(fig_daily, use_container_width=True)
    
    # Monthly trend
    monthly_bookings = df.groupby(df['Date'].dt.to_period('M')).size()
    fig_monthly = px.line(
        x=[str(period) for period in monthly_bookings.index],
        y=monthly_bookings.values,
        title="Monthly Booking Trend",
        markers=True
    )
    fig_monthly.update_layout(xaxis_title="Month", yaxis_title="Number of Bookings")
    st.plotly_chart(fig_monthly, use_container_width=True)
    
    # Peak hours insight
    peak_hour = hourly_bookings.idxmax()
    peak_day = day_counts.idxmax()
    
    st.markdown(f"""
    <div class="insight-box">
    <h4>⏰ Peak Times</h4>
    <ul>
    <li>Peak Hour: {peak_hour:02d}:00 with {hourly_bookings[peak_hour]:,} bookings</li>
    <li>Busiest Day: {peak_day} with {day_counts[peak_day]:,} bookings</li>
    <li>Recommended driver allocation: Focus on {peak_hour:02d}:00-{peak_hour+2:02d}:00 window</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def geographic_analysis(df):
    """Analyze geographic patterns"""
    st.markdown('<div class="section-header">📍 Geographic Analysis</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🚀 Top Pickup Locations")
        top_pickups = df['Pickup Location'].value_counts().head(10)
        fig_pickup = px.bar(
            x=top_pickups.values,
            y=top_pickups.index,
            orientation='h',
            title="Top 10 Pickup Locations",
            color=top_pickups.values,
            color_continuous_scale='greens'
        )
        st.plotly_chart(fig_pickup, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Top Drop Locations")
        top_drops = df['Drop Location'].value_counts().head(10)
        fig_drop = px.bar(
            x=top_drops.values,
            y=top_drops.index,
            orientation='h',
            title="Top 10 Drop Locations",
            color=top_drops.values,
            color_continuous_scale='oranges'
        )
        st.plotly_chart(fig_drop, use_container_width=True)
    
    # Popular routes
    df['Route'] = df['Pickup Location'] + ' → ' + df['Drop Location']
    top_routes = df['Route'].value_counts().head(10)
    
    st.subheader("🛣️ Most Popular Routes")
    fig_routes = px.bar(
        x=top_routes.values,
        y=top_routes.index,
        orientation='h',
        title="Top 10 Routes",
        color=top_routes.values,
        color_continuous_scale='purples'
    )
    st.plotly_chart(fig_routes, use_container_width=True)

def financial_analysis(df):
    """Analyze financial metrics"""
    st.markdown('<div class="section-header">💰 Financial Analysis</div>', unsafe_allow_html=True)
    
    completed_rides = df[df['Booking Status'] == 'Completed']
    total_revenue = completed_rides['Booking Value'].sum()
    total_distance = completed_rides['Ride Distance'].sum()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Revenue", f"₹{total_revenue:,.0f}")
        st.metric("Average Ride Value", f"₹{completed_rides['Booking Value'].mean():.0f}")
    
    with col2:
        st.metric("Total Distance", f"{total_distance:,.0f} km")
        st.metric("Revenue per Km", f"₹{total_revenue/total_distance:.2f}")
    
    with col3:
        st.metric("Completed Rides", f"{len(completed_rides):,}")
        st.metric("Success Rate", f"{len(completed_rides)/len(df)*100:.1f}%")
    
    # Revenue by vehicle type
    revenue_by_vehicle = completed_rides.groupby('Vehicle Type')['Booking Value'].sum().sort_values(ascending=False)
    
    fig_revenue = px.bar(
        x=revenue_by_vehicle.index,
        y=revenue_by_vehicle.values,
        title="Revenue Distribution by Vehicle Type",
        color=revenue_by_vehicle.values,
        color_continuous_scale='viridis'
    )
    fig_revenue.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig_revenue, use_container_width=True)
    
    # Monthly revenue trend
    monthly_revenue = completed_rides.groupby(completed_rides['Date'].dt.to_period('M'))['Booking Value'].sum()
    
    fig_monthly_rev = px.line(
        x=[str(period) for period in monthly_revenue.index],
        y=monthly_revenue.values,
        title="Monthly Revenue Trend",
        markers=True
    )
    fig_monthly_rev.update_layout(xaxis_title="Month", yaxis_title="Revenue (₹)")
    st.plotly_chart(fig_monthly_rev, use_container_width=True)

def customer_analysis(df):
    """Analyze customer behavior"""
    st.markdown('<div class="section-header">👥 Customer Analysis</div>', unsafe_allow_html=True)
    
    # Customer metrics
    customer_metrics = df.groupby('Customer ID').agg({
        'Booking ID': 'count',
        'Booking Status': lambda x: (x == 'Completed').sum(),
        'Booking Value': 'sum',
        'Vehicle Type': 'nunique'
    })
    
    customer_metrics.columns = ['Total_Bookings', 'Completed_Rides', 'Total_Spent', 'Vehicle_Types_Used']
    customer_metrics['Completion_Rate'] = (customer_metrics['Completed_Rides'] / customer_metrics['Total_Bookings'] * 100).round(2)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Customer segmentation by bookings
        booking_ranges = pd.cut(customer_metrics['Total_Bookings'], 
                               bins=[0, 1, 5, 10, 20, float('inf')], 
                               labels=['1 ride', '2-5 rides', '6-10 rides', '11-20 rides', '20+ rides'])
        segment_counts = booking_ranges.value_counts()
        
        fig_segments = px.pie(
            values=segment_counts.values,
            names=segment_counts.index,
            title="Customer Segmentation by Booking Frequency"
        )
        st.plotly_chart(fig_segments, use_container_width=True)
    
    with col2:
        # Spending distribution
        fig_spending = px.histogram(
            customer_metrics,
            x='Total_Spent',
            nbins=30,
            title="Customer Spending Distribution",
            color_discrete_sequence=['#1f77b4']
        )
        st.plotly_chart(fig_spending, use_container_width=True)
    
    # Customer insights
    avg_bookings = customer_metrics['Total_Bookings'].mean()
    avg_spending = customer_metrics['Total_Spent'].mean()
    multi_vehicle_users = (customer_metrics['Vehicle_Types_Used'] > 1).sum()
    high_value_customers = (customer_metrics['Total_Spent'] > 5000).sum()
    
    st.markdown(f"""
    <div class="insight-box">
    <h4>👥 Customer Insights</h4>
    <ul>
    <li>Average bookings per customer: {avg_bookings:.1f}</li>
    <li>Average spending per customer: ₹{avg_spending:.0f}</li>
    <li>Customers using multiple vehicle types: {multi_vehicle_users:,}</li>
    <li>High-value customers (>₹5000): {high_value_customers:,}</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def operational_kpis(df):
    """Display operational KPIs"""
    st.markdown('<div class="section-header">🎯 Operational KPIs</div>', unsafe_allow_html=True)
    
    total_bookings = len(df)
    completed_bookings = len(df[df['Booking Status'] == 'Completed'])
    cancelled_by_customer = len(df[df['Booking Status'] == 'Cancelled by Customer'])
    cancelled_by_driver = len(df[df['Booking Status'] == 'Cancelled by Driver'])
    no_driver_found = len(df[df['Booking Status'] == 'No Driver Found'])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        completion_rate = completed_bookings/total_bookings*100
        st.metric("Completion Rate", f"{completion_rate:.1f}%", 
                 delta=f"{completed_bookings:,} rides")
    
    with col2:
        customer_cancel_rate = cancelled_by_customer/total_bookings*100
        st.metric("Customer Cancellation", f"{customer_cancel_rate:.1f}%",
                 delta=f"{cancelled_by_customer:,} rides")
    
    with col3:
        driver_cancel_rate = cancelled_by_driver/total_bookings*100
        st.metric("Driver Cancellation", f"{driver_cancel_rate:.1f}%",
                 delta=f"{cancelled_by_driver:,} rides")
    
    with col4:
        no_driver_rate = no_driver_found/total_bookings*100
        st.metric("No Driver Found", f"{no_driver_rate:.1f}%",
                 delta=f"{no_driver_found:,} rides")
    
    # Ratings analysis
    avg_driver_rating = df['Driver Ratings'].mean()
    avg_customer_rating = df['Customer Rating'].mean()
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Average Driver Rating", f"{avg_driver_rating:.2f}/5.0")
    with col2:
        st.metric("Average Customer Rating", f"{avg_customer_rating:.2f}/5.0")

def executive_summary(df):
    """Generate executive summary"""
    st.markdown('<div class="section-header">📋 Executive Summary</div>', unsafe_allow_html=True)
    
    # Key metrics
    total_bookings = len(df)
    completed_rides = df[df['Booking Status'] == 'Completed']
    total_revenue = completed_rides['Booking Value'].sum()
    total_distance = completed_rides['Ride Distance'].sum()
    
    most_popular_vehicle = df['Vehicle Type'].value_counts().index[0]
    peak_hour = df['Hour'].value_counts().idxmax()
    busiest_day = df['DayOfWeek'].value_counts().idxmax()
    
    st.markdown(f"""
    <div class="insight-box">
    <h3>🔍 Key Business Insights</h3>
    <ul>
    <li><strong>Business Scale:</strong> {total_bookings:,} total bookings generating ₹{total_revenue:,.0f} revenue</li>
    <li><strong>Most Popular Vehicle:</strong> {most_popular_vehicle} dominates the market</li>
    <li><strong>Peak Operations:</strong> {peak_hour:02d}:00 hours on {busiest_day}s</li>
    <li><strong>Service Coverage:</strong> {total_distance:,.0f} km total distance covered</li>
    <li><strong>Customer Base:</strong> {df['Customer ID'].nunique():,} unique customers served</li>
    </ul>
    </div>
    
    <div class="insight-box">
    <h3>💡 Strategic Recommendations</h3>
    <ul>
    <li><strong>Fleet Optimization:</strong> Increase {most_popular_vehicle} fleet capacity</li>
    <li><strong>Driver Management:</strong> Ensure adequate driver availability during {peak_hour:02d}:00-{peak_hour+2:02d}:00</li>
    <li><strong>Service Quality:</strong> Address driver unavailability issues to improve completion rates</li>
    <li><strong>Revenue Growth:</strong> Focus on high-revenue vehicle categories and premium services</li>
    <li><strong>Customer Retention:</strong> Implement loyalty programs for frequent users</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def advanced_analytics(df):
    """Advanced analytics section with machine learning insights"""
    st.markdown('<div class="section-header">🔬 Advanced Analytics</div>', unsafe_allow_html=True)
    
    # Customer Segmentation using K-means clustering
    st.subheader("🎯 Customer Segmentation Analysis")
    
    # Prepare customer features for clustering
    customer_features = df.groupby('Customer ID').agg({
        'Booking ID': 'count',
        'Booking Value': ['sum', 'mean'],
        'Ride Distance': ['sum', 'mean'],
        'Booking Status': lambda x: (x == 'Completed').sum(),
        'Vehicle Type': 'nunique'
    }).round(2)
    
    customer_features.columns = [
        'Total_Bookings', 'Total_Spent', 'Avg_Booking_Value',
        'Total_Distance', 'Avg_Distance', 'Completed_Rides', 'Vehicle_Types_Used'
    ]
    
    customer_features['Completion_Rate'] = (customer_features['Completed_Rides'] / customer_features['Total_Bookings']).fillna(0)
    
    # Perform K-means clustering
    features_for_clustering = ['Total_Bookings', 'Total_Spent', 'Avg_Booking_Value', 'Completion_Rate']
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(customer_features[features_for_clustering].fillna(0))
    
    kmeans = KMeans(n_clusters=4, random_state=42)
    customer_features['Segment'] = kmeans.fit_predict(scaled_features)
    
    # Define segment names
    segment_names = {0: 'Budget Conscious', 1: 'Premium Users', 2: 'Frequent Riders', 3: 'Occasional Users'}
    customer_features['Segment_Name'] = customer_features['Segment'].map(segment_names)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Customer segments pie chart
        segment_counts = customer_features['Segment_Name'].value_counts()
        fig_segments = px.pie(
            values=segment_counts.values,
            names=segment_counts.index,
            title="Customer Segmentation",
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig_segments, use_container_width=True)
    
    with col2:
        # Segment characteristics scatter plot
        fig_scatter = px.scatter(
            customer_features,
            x='Total_Bookings',
            y='Total_Spent',
            color='Segment_Name',
            size='Avg_Booking_Value',
            title="Customer Segments by Spending vs Frequency",
            hover_data=['Completion_Rate']
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Segment analysis table
    segment_analysis = customer_features.groupby('Segment_Name').agg({
        'Total_Bookings': ['count', 'mean'],
        'Total_Spent': 'mean',
        'Avg_Booking_Value': 'mean',
        'Completion_Rate': 'mean'
    }).round(2)
    
    segment_analysis.columns = ['Customer_Count', 'Avg_Bookings', 'Avg_Total_Spent', 'Avg_Booking_Value', 'Avg_Completion_Rate']
    
    st.subheader("📊 Segment Characteristics")
    st.dataframe(segment_analysis, use_container_width=True)

def predictive_analytics(df):
    """Predictive analytics and forecasting"""
    st.markdown('<div class="section-header">🔮 Predictive Analytics</div>', unsafe_allow_html=True)
    
    # Demand forecasting based on historical patterns
    st.subheader("📈 Demand Forecasting")
    
    # Daily demand trend
    daily_demand = df.groupby('Date').size().reset_index(name='Bookings')
    daily_demand['Day_of_Week'] = daily_demand['Date'].dt.day_name()
    daily_demand['Week'] = daily_demand['Date'].dt.isocalendar().week
    daily_demand['Moving_Avg_7'] = daily_demand['Bookings'].rolling(window=7).mean()
    
    # Forecast next 7 days based on moving average
    last_7_days_avg = daily_demand['Bookings'].tail(7).mean()
    future_dates = pd.date_range(start=daily_demand['Date'].max() + timedelta(days=1), periods=7)
    forecast_demand = [last_7_days_avg] * 7
    
    # Create forecast visualization
    fig_forecast = go.Figure()
    
    # Historical data
    fig_forecast.add_trace(go.Scatter(
        x=daily_demand['Date'],
        y=daily_demand['Bookings'],
        mode='lines',
        name='Historical Demand',
        line=dict(color='blue')
    ))
    
    # Moving average
    fig_forecast.add_trace(go.Scatter(
        x=daily_demand['Date'],
        y=daily_demand['Moving_Avg_7'],
        mode='lines',
        name='7-Day Moving Average',
        line=dict(color='orange', dash='dash')
    ))
    
    # Forecast
    fig_forecast.add_trace(go.Scatter(
        x=future_dates,
        y=forecast_demand,
        mode='lines+markers',
        name='7-Day Forecast',
        line=dict(color='red', dash='dot')
    ))
    
    fig_forecast.update_layout(
        title='Demand Forecasting - Next 7 Days',
        xaxis_title='Date',
        yaxis_title='Number of Bookings'
    )
    
    st.plotly_chart(fig_forecast, use_container_width=True)
    
    # Churn risk analysis
    st.subheader("⚠️ Churn Risk Analysis")
    
    # Define churn based on recency
    latest_date = df['Date'].max()
    customer_last_booking = df.groupby('Customer ID')['Date'].max()
    days_since_last_booking = (latest_date - customer_last_booking).dt.days
    
    churn_risk = pd.DataFrame({
        'Customer_ID': customer_last_booking.index,
        'Last_Booking_Date': customer_last_booking.values,
        'Days_Since_Last_Booking': days_since_last_booking.values
    })
    
    # Define risk categories
    churn_risk['Risk_Level'] = pd.cut(
        churn_risk['Days_Since_Last_Booking'],
        bins=[0, 7, 14, 30, float('inf')],
        labels=['Low Risk', 'Medium Risk', 'High Risk', 'Critical Risk']
    )
    
    risk_counts = churn_risk['Risk_Level'].value_counts()
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Risk distribution
        fig_risk = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            title="Customer Churn Risk Distribution",
            color_discrete_sequence=['green', 'yellow', 'orange', 'red']
        )
        st.plotly_chart(fig_risk, use_container_width=True)
    
    with col2:
        # Risk by days histogram
        fig_hist = px.histogram(
            churn_risk,
            x='Days_Since_Last_Booking',
            nbins=30,
            title="Days Since Last Booking Distribution",
            color_discrete_sequence=['#1f77b4']
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # Churn insights
    critical_customers = (churn_risk['Risk_Level'] == 'Critical Risk').sum()
    high_risk_customers = (churn_risk['Risk_Level'] == 'High Risk').sum()
    
    st.markdown(f"""
    <div class="insight-box">
    <h4>⚠️ Churn Risk Insights</h4>
    <ul>
    <li>Critical Risk Customers: {critical_customers:,} (>30 days inactive)</li>
    <li>High Risk Customers: {high_risk_customers:,} (14-30 days inactive)</li>
    <li>Immediate Action Required: {critical_customers + high_risk_customers:,} customers</li>
    <li>Recommended: Launch retention campaigns for at-risk customers</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def pricing_analytics(df):
    """Pricing and revenue optimization analytics"""
    st.markdown('<div class="section-header">💰 Pricing Analytics</div>', unsafe_allow_html=True)
    
    completed_rides = df[df['Booking Status'] == 'Completed'].copy()
    
    # Price per kilometer analysis
    completed_rides['Price_Per_Km'] = completed_rides['Booking Value'] / completed_rides['Ride Distance']
    completed_rides['Price_Per_Km'] = completed_rides['Price_Per_Km'].replace([np.inf, -np.inf], np.nan)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Price distribution by vehicle type
        fig_price_dist = px.box(
            completed_rides,
            x='Vehicle Type',
            y='Booking Value',
            title="Price Distribution by Vehicle Type",
            color='Vehicle Type'
        )
        fig_price_dist.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_price_dist, use_container_width=True)
    
    with col2:
        # Price per km by vehicle type
        price_per_km_clean = completed_rides.dropna(subset=['Price_Per_Km'])
        fig_ppk = px.box(
            price_per_km_clean,
            x='Vehicle Type',
            y='Price_Per_Km',
            title="Price per Kilometer by Vehicle Type",
            color='Vehicle Type'
        )
        fig_ppk.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_ppk, use_container_width=True)
    
    # Revenue optimization opportunities
    st.subheader("🎯 Revenue Optimization Opportunities")
    
    # Peak hour pricing analysis
    hourly_pricing = completed_rides.groupby('Hour').agg({
        'Booking Value': ['mean', 'count'],
        'Price_Per_Km': 'mean'
    }).round(2)
    
    hourly_pricing.columns = ['Avg_Price', 'Ride_Count', 'Avg_Price_Per_Km']
    
    fig_hourly_pricing = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig_hourly_pricing.add_trace(
        go.Scatter(x=hourly_pricing.index, y=hourly_pricing['Avg_Price'], name="Average Price"),
        secondary_y=False,
    )
    
    fig_hourly_pricing.add_trace(
        go.Scatter(x=hourly_pricing.index, y=hourly_pricing['Ride_Count'], name="Ride Count"),
        secondary_y=True,
    )
    
    fig_hourly_pricing.update_xaxes(title_text="Hour of Day")
    fig_hourly_pricing.update_yaxes(title_text="Average Price (₹)", secondary_y=False)
    fig_hourly_pricing.update_yaxes(title_text="Number of Rides", secondary_y=True)
    fig_hourly_pricing.update_layout(title_text="Hourly Pricing vs Demand")
    
    st.plotly_chart(fig_hourly_pricing, use_container_width=True)
    
    # Dynamic pricing recommendations
    peak_hours = hourly_pricing.nlargest(3, 'Ride_Count').index.tolist()
    low_demand_hours = hourly_pricing.nsmallest(3, 'Ride_Count').index.tolist()
    
    st.markdown(f"""
    <div class="insight-box">
    <h4>💡 Dynamic Pricing Recommendations</h4>
    <ul>
    <li><strong>Peak Hours ({', '.join([f'{h:02d}:00' for h in peak_hours])}):</strong> Consider surge pricing (15-25% increase)</li>
    <li><strong>Low Demand Hours ({', '.join([f'{h:02d}:00' for h in low_demand_hours])}):</strong> Offer discounts to increase utilization</li>
    <li><strong>Premium Vehicles:</strong> Higher price elasticity - can support premium pricing</li>
    <li><strong>Distance-based:</strong> Optimize per-km rates for longer rides</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def performance_benchmarks(df):
    """Performance benchmarks and KPI tracking"""
    st.markdown('<div class="section-header">📊 Performance Benchmarks</div>', unsafe_allow_html=True)
    
    # Define benchmark metrics
    total_bookings = len(df)
    completed_bookings = len(df[df['Booking Status'] == 'Completed'])
    completion_rate = completed_bookings / total_bookings * 100
    
    # Industry benchmarks (example values)
    industry_benchmarks = {
        'Completion Rate': {'actual': completion_rate, 'benchmark': 85.0, 'target': 90.0},
        'Customer Cancellation': {'actual': len(df[df['Booking Status'] == 'Cancelled by Customer']) / total_bookings * 100, 'benchmark': 12.0, 'target': 8.0},
        'Driver Cancellation': {'actual': len(df[df['Booking Status'] == 'Cancelled by Driver']) / total_bookings * 100, 'benchmark': 8.0, 'target': 5.0},
        'Average Rating': {'actual': df['Driver Ratings'].mean(), 'benchmark': 4.2, 'target': 4.5}
    }
    
    # Create benchmark visualization
    metrics = list(industry_benchmarks.keys())
    actual_values = [industry_benchmarks[m]['actual'] for m in metrics]
    benchmark_values = [industry_benchmarks[m]['benchmark'] for m in metrics]
    target_values = [industry_benchmarks[m]['target'] for m in metrics]
    
    fig_benchmark = go.Figure()
    
    fig_benchmark.add_trace(go.Bar(
        name='Actual Performance',
        x=metrics,
        y=actual_values,
        marker_color='lightblue'
    ))
    
    fig_benchmark.add_trace(go.Bar(
        name='Industry Benchmark',
        x=metrics,
        y=benchmark_values,
        marker_color='orange'
    ))
    
    fig_benchmark.add_trace(go.Bar(
        name='Target',
        x=metrics,
        y=target_values,
        marker_color='green'
    ))
    
    fig_benchmark.update_layout(
        title='Performance vs Industry Benchmarks',
        barmode='group',
        yaxis_title='Percentage / Rating'
    )
    
    st.plotly_chart(fig_benchmark, use_container_width=True)
    
    # Performance scorecard
    st.subheader("📈 Performance Scorecard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    for i, (metric, values) in enumerate(industry_benchmarks.items()):
        col = [col1, col2, col3, col4][i]
        
        with col:
            actual = values['actual']
            benchmark = values['benchmark']
            target = values['target']
            
            # Determine performance status
            if actual >= target:
                status = "🟢 Excellent"
                delta_color = "normal"
            elif actual >= benchmark:
                status = "🟡 Good"
                delta_color = "normal"
            else:
                status = "🔴 Needs Improvement"
                delta_color = "inverse"
            
            if 'Rate' in metric or 'Cancellation' in metric:
                st.metric(
                    label=metric,
                    value=f"{actual:.1f}%",
                    delta=f"{actual - benchmark:.1f}% vs benchmark",
                    delta_color=delta_color
                )
            else:
                st.metric(
                    label=metric,
                    value=f"{actual:.2f}",
                    delta=f"{actual - benchmark:.2f} vs benchmark",
                    delta_color=delta_color
                )
            
            st.write(status)

def operational_efficiency(df):
    """Operational efficiency analysis"""
    st.markdown('<div class="section-header">⚙️ Operational Efficiency</div>', unsafe_allow_html=True)
    
    # Vehicle utilization analysis
    st.subheader("🚗 Vehicle Utilization Analysis")
    
    vehicle_utilization = df.groupby('Vehicle Type').agg({
        'Booking ID': 'count',
        'Ride Distance': 'sum',
        'Booking Status': lambda x: (x == 'Completed').sum(),
        'Booking Value': 'sum'
    }).round(2)
    
    vehicle_utilization.columns = ['Total_Bookings', 'Total_Distance', 'Completed_Rides', 'Total_Revenue']
    vehicle_utilization['Utilization_Rate'] = (vehicle_utilization['Completed_Rides'] / vehicle_utilization['Total_Bookings'] * 100).round(2)
    vehicle_utilization['Revenue_Per_Booking'] = (vehicle_utilization['Total_Revenue'] / vehicle_utilization['Total_Bookings']).round(2)
    vehicle_utilization['Revenue_Per_Km'] = (vehicle_utilization['Total_Revenue'] / vehicle_utilization['Total_Distance']).round(2)
    
    # Efficiency score (composite metric)
    scaler = StandardScaler()
    efficiency_features = vehicle_utilization[['Utilization_Rate', 'Revenue_Per_Booking', 'Revenue_Per_Km']].fillna(0)
    efficiency_scaled = scaler.fit_transform(efficiency_features)
    vehicle_utilization['Efficiency_Score'] = np.mean(efficiency_scaled, axis=1)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Utilization vs Revenue scatter
        fig_util = px.scatter(
            vehicle_utilization.reset_index(),
            x='Utilization_Rate',
            y='Revenue_Per_Booking',
            size='Total_Bookings',
            color='Vehicle Type',
            title="Vehicle Utilization vs Revenue Efficiency",
            hover_data=['Total_Distance']
        )
        st.plotly_chart(fig_util, use_container_width=True)
    
    with col2:
        # Efficiency score ranking
        efficiency_ranking = vehicle_utilization.sort_values('Efficiency_Score', ascending=False)
        fig_efficiency = px.bar(
            x=efficiency_ranking.index,
            y=efficiency_ranking['Efficiency_Score'],
            title="Vehicle Type Efficiency Ranking",
            color=efficiency_ranking['Efficiency_Score'],
            color_continuous_scale='viridis'
        )
        fig_efficiency.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_efficiency, use_container_width=True)
    
    # Detailed efficiency table
    st.subheader("📊 Detailed Efficiency Metrics")
    st.dataframe(vehicle_utilization.sort_values('Efficiency_Score', ascending=False), use_container_width=True)
    
    # Driver performance analysis
    st.subheader("👨‍💼 Driver Performance Insights")
    
    # Calculate driver-related metrics
    driver_performance = df.groupby('Vehicle Type').agg({
        'Driver Ratings': ['mean', 'count'],
        'Booking Status': lambda x: (x == 'Cancelled by Driver').sum()
    }).round(2)
    
    driver_performance.columns = ['Avg_Driver_Rating', 'Total_Ratings', 'Driver_Cancellations']
    driver_performance['Driver_Cancellation_Rate'] = (driver_performance['Driver_Cancellations'] / df.groupby('Vehicle Type').size() * 100).round(2)
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_rating = px.bar(
            x=driver_performance.index,
            y=driver_performance['Avg_Driver_Rating'],
            title="Average Driver Rating by Vehicle Type",
            color=driver_performance['Avg_Driver_Rating'],
            color_continuous_scale='RdYlGn'
        )
        fig_rating.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_rating, use_container_width=True)
    
    with col2:
        fig_cancel = px.bar(
            x=driver_performance.index,
            y=driver_performance['Driver_Cancellation_Rate'],
            title="Driver Cancellation Rate by Vehicle Type",
            color=driver_performance['Driver_Cancellation_Rate'],
            color_continuous_scale='Reds'
        )
        fig_cancel.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_cancel, use_container_width=True)

def market_analysis(df):
    """Market analysis and competitive insights"""
    st.markdown('<div class="section-header">📈 Market Analysis</div>', unsafe_allow_html=True)
    
    # Market share and growth analysis
    st.subheader("🏆 Market Share Analysis")
    
    # Calculate market share by vehicle type over time
    monthly_vehicle_share = df.groupby([df['Date'].dt.to_period('M'), 'Vehicle Type']).size().unstack(fill_value=0)
    monthly_vehicle_share_pct = monthly_vehicle_share.div(monthly_vehicle_share.sum(axis=1), axis=0) * 100
    
    # Create stacked area chart for market share evolution
    fig_market_share = go.Figure()
    
    colors = px.colors.qualitative.Set3
    for i, vehicle_type in enumerate(monthly_vehicle_share_pct.columns):
        fig_market_share.add_trace(go.Scatter(
            x=[str(period) for period in monthly_vehicle_share_pct.index],
            y=monthly_vehicle_share_pct[vehicle_type],
            mode='lines',
            stackgroup='one',
            name=vehicle_type,
            fill='tonexty' if i > 0 else 'tozeroy',
            line=dict(color=colors[i % len(colors)])
        ))
    
    fig_market_share.update_layout(
        title='Market Share Evolution by Vehicle Type',
        xaxis_title='Month',
        yaxis_title='Market Share (%)',
        hovermode='x unified'
    )
    
    st.plotly_chart(fig_market_share, use_container_width=True)
    
    # Growth rate analysis
    st.subheader("📊 Growth Rate Analysis")
    
    monthly_bookings = df.groupby(df['Date'].dt.to_period('M')).size()
    monthly_growth = monthly_bookings.pct_change() * 100
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Monthly growth rate
        fig_growth = px.bar(
            x=[str(period) for period in monthly_growth.index],
            y=monthly_growth.values,
            title="Monthly Growth Rate",
            color=monthly_growth.values,
            color_continuous_scale='RdYlGn'
        )
        fig_growth.update_layout(yaxis_title='Growth Rate (%)')
        st.plotly_chart(fig_growth, use_container_width=True)
    
    with col2:
        # Cumulative bookings
        cumulative_bookings = monthly_bookings.cumsum()
        fig_cumulative = px.line(
            x=[str(period) for period in cumulative_bookings.index],
            y=cumulative_bookings.values,
            title="Cumulative Bookings Growth",
            markers=True
        )
        fig_cumulative.update_layout(yaxis_title='Cumulative Bookings')
        st.plotly_chart(fig_cumulative, use_container_width=True)
    
    # Market insights
    avg_growth_rate = monthly_growth.mean()
    latest_month_growth = monthly_growth.iloc[-1]
    total_growth = ((monthly_bookings.iloc[-1] - monthly_bookings.iloc[0]) / monthly_bookings.iloc[0] * 100)
    
    st.markdown(f"""
    <div class="insight-box">
    <h4>📈 Market Growth Insights</h4>
    <ul>
    <li>Average Monthly Growth Rate: {avg_growth_rate:.1f}%</li>
    <li>Latest Month Growth: {latest_month_growth:.1f}%</li>
    <li>Total Period Growth: {total_growth:.1f}%</li>
    <li>Market Trend: {'📈 Growing' if avg_growth_rate > 0 else '📉 Declining' if avg_growth_rate < 0 else '➡️ Stable'}</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

def main():
    """Main dashboard function"""
    # Header
    st.markdown('<h1 class="main-header">🚗 NCR Ride-Sharing Analytics Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data
    df = load_and_clean_data()
    
    if df is None:
        st.error("Failed to load data. Please ensure 'ncr_ride_bookings.csv' is in the same directory.")
        return
    
    # Sidebar filters
    st.sidebar.header("📊 Dashboard Filters")
    
    # Date range filter
    min_date = df['Date'].min()
    max_date = df['Date'].max()
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    # Vehicle type filter
    vehicle_types = ['All'] + list(df['Vehicle Type'].unique())
    selected_vehicle = st.sidebar.selectbox("Select Vehicle Type", vehicle_types)
    
    # Booking status filter
    booking_statuses = ['All'] + list(df['Booking Status'].unique())
    selected_status = st.sidebar.selectbox("Select Booking Status", booking_statuses)
    
    # Apply filters
    filtered_df = df.copy()
    
    if len(date_range) == 2:
        filtered_df = filtered_df[
            (filtered_df['Date'] >= pd.to_datetime(date_range[0])) & 
            (filtered_df['Date'] <= pd.to_datetime(date_range[1]))
        ]
    
    if selected_vehicle != 'All':
        filtered_df = filtered_df[filtered_df['Vehicle Type'] == selected_vehicle]
    
    if selected_status != 'All':
        filtered_df = filtered_df[filtered_df['Booking Status'] == selected_status]
    
    # Show filtered data info
    st.sidebar.info(f"Showing {len(filtered_df):,} records out of {len(df):,}")
    
    # Main dashboard sections
    if len(filtered_df) > 0:
        # KPI Metrics
        create_kpi_metrics(filtered_df)
        
        # Tabs for different analyses
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10, tab11 = st.tabs([
            "🚗 Vehicle Analysis", 
            "📊 Booking Status", 
            "⏰ Temporal Patterns", 
            "📍 Geographic", 
            "💰 Financial", 
            "👥 Customer Analysis",
            "🔬 Advanced Analytics",
            "🔮 Predictive Analytics",
            "💰 Pricing Analytics",
            "⚙️ Operational Efficiency",
            "📈 Market Analysis"
        ])
        
        with tab1:
            vehicle_type_analysis(filtered_df)
            
        with tab2:
            booking_status_analysis(filtered_df)
            
        with tab3:
            temporal_analysis(filtered_df)
            
        with tab4:
            geographic_analysis(filtered_df)
            
        with tab5:
            financial_analysis(filtered_df)
            
        with tab6:
            customer_analysis(filtered_df)
            
        with tab7:
            advanced_analytics(filtered_df)
            
        with tab8:
            predictive_analytics(filtered_df)
            
        with tab9:
            pricing_analytics(filtered_df)
            
        with tab10:
            operational_efficiency(filtered_df)
            performance_benchmarks(filtered_df)
            
        with tab11:
            market_analysis(filtered_df)
            executive_summary(filtered_df)
    
    else:
        st.warning("No data available for the selected filters.")
    
    # Footer
    st.markdown("---")
    st.markdown("**NCR Ride-Sharing Analytics Dashboard** | Built with Streamlit | Advanced Data Analytics Project")

if __name__ == "__main__":
    main()
